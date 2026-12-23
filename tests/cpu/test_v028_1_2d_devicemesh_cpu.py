# Copyright 2026 ZipSR-AdamW Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""4-rank CPU `gloo` `2D DeviceMesh` `(fsdp, tp)` tests for `ZipSRState4Bit` and Async DCP."""

from __future__ import annotations

import os
import socket
import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from zipsr_adamw._dtensor import _import_dtensor, is_dtensor, unwrap_local
from zipsr_adamw.core.state_subclass import is_zipsr_state_4bit
from zipsr_adamw.distributed.async_dcp import AsyncZipSRCheckpointAdapter
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.seed import extract_dtensor_shard_coord


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_2d_model(mesh_2d: object) -> nn.Module:
    dt_cls = _import_dtensor()
    del dt_cls
    try:
        from torch.distributed.tensor import Replicate, Shard, distribute_tensor
    except ImportError:
        from torch.distributed._tensor import (  # type: ignore[no-redef]
            Replicate,
            Shard,
            distribute_tensor,
        )

    torch.manual_seed(1234)
    g_col = torch.randn(256, 256, dtype=torch.bfloat16)
    g_row = torch.randn(256, 256, dtype=torch.bfloat16)
    g_norm = torch.linspace(0.5, 1.5, 256, dtype=torch.float32)

    m = nn.Module()
    m.w_col = nn.Parameter(distribute_tensor(g_col, mesh_2d, [Shard(0), Shard(0)]))
    m.w_row = nn.Parameter(distribute_tensor(g_row, mesh_2d, [Shard(0), Shard(1)]))
    m.norm_w = nn.Parameter(distribute_tensor(g_norm, mesh_2d, [Replicate(), Replicate()]))
    return m


def _worker_2d_mesh(rank: int, world_size: int, port: int, ckpt_root: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        try:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.tensor import Replicate
        except ImportError:
            from torch.distributed._tensor import Replicate  # type: ignore[no-redef]
            from torch.distributed.device_mesh import init_device_mesh

        mesh_2d = init_device_mesh("cpu", (2, 2), mesh_dim_names=("fsdp", "tp"))
        model = _make_2d_model(mesh_2d)
        opt = ZipSRAdamW(
            model,
            lr=1e-3,
            weight_decay=0.01,
            state_format="auto",
            use_triton=False,
            global_seed=77,
        )
        # Assertion 1: auto -> subclass DTensor(ZipSRState4Bit) for 2D sharded params, FP32 norm.
        assert opt.state_format == "subclass"

        # Assertion 2: distinct shard coords on 4 ranks for w_col/w_row, shared (0, 0) for norm_w.
        c_col = extract_dtensor_shard_coord(model.w_col)
        c_row = extract_dtensor_shard_coord(model.w_row)
        c_norm = extract_dtensor_shard_coord(model.norm_w)
        all_col: list[object] = [None] * world_size
        all_row: list[object] = [None] * world_size
        all_norm: list[object] = [None] * world_size
        dist.all_gather_object(all_col, c_col)
        dist.all_gather_object(all_row, c_row)
        dist.all_gather_object(all_norm, c_norm)
        assert len(set(all_col)) == 4, f"Expected 4 distinct w_col coords, got {all_col}"
        assert len(set(all_row)) == 4, f"Expected 4 distinct w_row coords, got {all_row}"
        assert all(x == all_norm[0] for x in all_norm), f"Expected uniform norm coords: {all_norm}"

        dt_cls = _import_dtensor()
        # Assertion 3: 3 steps produce finite 4-bit subclass state and bit-identical norm_w.
        for step_i in range(3):
            torch.manual_seed(1000 + step_i * 10 + rank)
            model.w_col.grad = dt_cls.from_local(
                torch.randn_like(unwrap_local(model.w_col)) * 0.05,
                mesh_2d,
                model.w_col.placements,
                run_check=False,
            )
            model.w_row.grad = dt_cls.from_local(
                torch.randn_like(unwrap_local(model.w_row)) * 0.05,
                mesh_2d,
                model.w_row.placements,
                run_check=False,
            )
            torch.manual_seed(5000 + step_i)
            model.norm_w.grad = dt_cls.from_local(
                torch.randn_like(unwrap_local(model.norm_w)) * 0.01,
                mesh_2d,
                model.norm_w.placements,
                run_check=False,
            )
            opt.step()
            opt.zero_grad(set_to_none=True)

        for p_2d in (model.w_col, model.w_row):
            st_p = opt.state[p_2d]
            assert is_dtensor(st_p["exp_avg"]) and is_dtensor(st_p["exp_avg_sq"])
            m_loc = unwrap_local(st_p["exp_avg"])
            v_loc = unwrap_local(st_p["exp_avg_sq"])
            assert is_zipsr_state_4bit(m_loc) and is_zipsr_state_4bit(v_loc)
            assert torch.isfinite(m_loc.scale).all() and torch.isfinite(v_loc.scale).all()
            assert torch.isfinite(unwrap_local(p_2d)).all()
        assert unwrap_local(opt.state[model.norm_w]["exp_avg"]).dtype == torch.float32
        norm_local = unwrap_local(model.norm_w).detach().clone()
        norm_gather = [torch.empty_like(norm_local) for _ in range(world_size)]
        dist.all_gather(norm_gather, norm_local)
        for rg in norm_gather[1:]:
            assert torch.equal(norm_gather[0], rg)

        # Assertion 4: full_tensor() / redistribute to [Replicate(), Replicate()] shape [256, 256].
        for p_2d in (model.w_col, model.w_row):
            ea = opt.state[p_2d]["exp_avg"]
            full_ea = ea.full_tensor()
            red_ea = ea.redistribute(mesh_2d, [Replicate(), Replicate()])
            assert tuple(full_ea.shape) == (256, 256)
            assert tuple(red_ea.shape) == (256, 256)
            full_loc = unwrap_local(full_ea)
            assert is_zipsr_state_4bit(full_loc)
            assert torch.isfinite(full_loc.scale).all()
            assert torch.isfinite(full_loc.dequantize()).all()

        # Assertion 5: AsyncZipSRCheckpointAdapter round-trip for both posix & iouring_fdp.
        for backend in ("posix", "iouring_fdp"):
            ckpt_dir = Path(ckpt_root) / backend
            fdp_kw = {"prefer_iouring": False, "prefer_odirect": False, "chunk_bytes": 65536}
            with AsyncZipSRCheckpointAdapter(
                model,
                opt,
                world_size=world_size,
                use_pinned_mem=False,
                storage_backend=backend,
                fdp_kwargs=fdp_kw if backend == "iouring_fdp" else None,
            ) as adapter:
                h = adapter.async_save(ckpt_dir)
                assert h.telemetry["storage_backend"] == backend
                h.result()
            dist.barrier()

            fresh_model = _make_2d_model(mesh_2d)
            fresh_opt = ZipSRAdamW(
                fresh_model,
                lr=1e-3,
                weight_decay=0.01,
                state_format="auto",
                use_triton=False,
                global_seed=77,
            )
            with AsyncZipSRCheckpointAdapter(
                fresh_model,
                fresh_opt,
                world_size=world_size,
                use_pinned_mem=False,
                storage_backend=backend,
                fdp_kwargs=fdp_kw if backend == "iouring_fdp" else None,
            ) as r_adapter:
                r_adapter.load(ckpt_dir)

            for name, orig_p, new_p in (
                ("w_col", model.w_col, fresh_model.w_col),
                ("w_row", model.w_row, fresh_model.w_row),
            ):
                assert torch.equal(unwrap_local(orig_p), unwrap_local(new_p)), f"{backend}:{name} w"
                om = unwrap_local(opt.state[orig_p]["exp_avg"])
                nm = unwrap_local(fresh_opt.state[new_p]["exp_avg"])
                assert torch.equal(om.codes, nm.codes), f"{backend}:{name} m.codes"
                assert torch.equal(om.scale, nm.scale), f"{backend}:{name} m.scale"
            assert torch.equal(unwrap_local(model.norm_w), unwrap_local(fresh_model.norm_w))
            dist.barrier()
    finally:
        dist.destroy_process_group()


def test_2d_devicemesh_fsdp_tp_cpu_gloo_roundtrip() -> None:
    if not dist.is_available():
        pytest.skip("torch.distributed unavailable")
    try:
        import torch.distributed.device_mesh  # noqa: F401
    except ImportError:
        pytest.skip("DeviceMesh unavailable in this PyTorch build")

    port = _find_free_port()
    with tempfile.TemporaryDirectory(prefix="zipsr_2d_mesh_") as tmp:
        mp.spawn(_worker_2d_mesh, args=(4, port, tmp), nprocs=4, join=True)
