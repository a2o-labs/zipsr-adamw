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
"""CPU & unprivileged NVMe tests for Path A hardened `io_uring` `O_DIRECT` + FDP DCP backend."""

from __future__ import annotations

import ast
import ctypes
import errno
import json
import os
import stat
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.metadata import Metadata

from zipsr_adamw import ZipSRAdamW
from zipsr_adamw.distributed.async_dcp import AsyncZipSRCheckpointAdapter
from zipsr_adamw.distributed.dcp_fdp_writer import (
    ZipSRIOUringFDPStorageReader,
    ZipSRIOUringFDPStorageWriter,
    _encode_metadata_json,
    _safe_slab_path,
    classify_dcp_fqn,
)
from zipsr_adamw.distributed.iouring_fdp import (
    ODIRECT_ALIGNMENT_BYTES,
    AlignedBuffer,
    FDPStreamClass,
    IoCqringOffsets,
    IoSqringOffsets,
    IoUringCqe,
    IoUringParams,
    IoUringRing,
    IoUringSqe,
    align_up,
    is_page_aligned,
    probe_iouring_fdp_capabilities,
)


def _count_open_fds() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return -1


def test_zero_pickle_import_in_dcp_fdp_writer() -> None:
    p = Path(__file__).resolve().parents[2] / "src/zipsr_adamw/distributed/dcp_fdp_writer.py"
    tree = ast.parse(p.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(a.name != "pickle" for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module != "pickle"


def test_iouring_struct_abi_offsets_and_alignment() -> None:
    assert ctypes.sizeof(IoSqringOffsets) == 40
    assert ctypes.sizeof(IoCqringOffsets) == 40
    assert ctypes.sizeof(IoUringParams) == 120
    assert IoUringParams.sq_off.offset == 40
    assert IoUringParams.cq_off.offset == 80
    assert ctypes.sizeof(IoUringSqe) == 64
    assert IoUringSqe.opcode.offset == 0
    assert IoUringSqe.fd.offset == 4
    assert IoUringSqe.off.offset == 8
    assert IoUringSqe.addr.offset == 16
    assert IoUringSqe.len.offset == 24
    assert IoUringSqe.rw_flags.offset == 28
    assert IoUringSqe.user_data.offset == 32
    assert IoUringSqe.buf_index.offset == 40
    assert IoUringSqe.personality.offset == 42
    assert IoUringSqe.write_stream.offset == 44
    assert ctypes.sizeof(IoUringCqe) == 16
    assert IoUringCqe.user_data.offset == 0
    assert IoUringCqe.res.offset == 8
    assert IoUringCqe.flags.offset == 12

    assert align_up(1, 4096) == 4096
    assert align_up(4096, 4096) == 4096
    assert align_up(4097, 4096) == 8192
    assert is_page_aligned(0, 4096, 8192)
    assert not is_page_aligned(16, 4096, 0)
    assert not is_page_aligned(0, 128, 0)
    assert not is_page_aligned(0, 4096, 256)

    with AlignedBuffer(5000) as buf:
        assert buf.size == 8192
        assert buf.addr % ODIRECT_ALIGNMENT_BYTES == 0
        buf.write_bytes(0, b"zipsr")
        buf.zero_range(5, 8192)
        assert buf.read_bytes(0, 8) == b"zipsr\x00\x00\x00"
        buf.close()


def test_stream_classification_capability_probe_and_kver_gate(tmp_path: Path) -> None:
    assert classify_dcp_fqn("app.model.layers.0.proj.weight") is FDPStreamClass.HOT_WEIGHTS
    assert classify_dcp_fqn("app.opt.state.0.m_q") is FDPStreamClass.OPT_STATE_4BIT
    assert classify_dcp_fqn("app.opt.state.0.v_scale") is FDPStreamClass.OPT_STATE_4BIT
    assert classify_dcp_fqn("app.opt.state.0.kahan_i8") is FDPStreamClass.OPT_STATE_4BIT
    assert classify_dcp_fqn("app.ema.shadows.layer0") is FDPStreamClass.EMA_AND_COLD
    assert classify_dcp_fqn("app.extra_state.step") is FDPStreamClass.EMA_AND_COLD

    caps = probe_iouring_fdp_capabilities(tmp_path)
    assert caps.recommended_backend in ("io_uring_odirect", "pwrite_odirect", "pwrite_buffered")
    assert ZipSRIOUringFDPStorageWriter.validate_checkpoint_id(tmp_path)
    assert ZipSRIOUringFDPStorageReader.validate_checkpoint_id(tmp_path)
    assert not ZipSRIOUringFDPStorageWriter.validate_checkpoint_id("s3://bucket/ckpt")

    # Mock Linux 6.8 kernel -> sqe.write_stream MUST stay disabled.
    with patch(
        "zipsr_adamw.distributed.iouring_fdp.platform.release", return_value="6.8.12-generic"
    ):
        caps_old = probe_iouring_fdp_capabilities(tmp_path)
        assert caps_old.kernel_major_minor == (6, 8)
        assert caps_old.sqe_write_stream_ok is False
        assert "sqe_write_stream_requires_linux_6_16" in caps_old.notes

    # Simulate seccomp blocking io_uring_setup -> graceful fallback to pwrite_*.
    with patch(
        "zipsr_adamw.distributed.iouring_fdp.IoUringRing",
        side_effect=OSError(errno.EPERM, "blocked"),
    ):
        fb = probe_iouring_fdp_capabilities(tmp_path)
        assert not fb.io_uring_setup_ok
        assert fb.recommended_backend in ("pwrite_odirect", "pwrite_buffered")

    # Simulate tmpfs rejecting O_DIRECT -> graceful fallback to pwrite_buffered.
    dummy_fd = os.open(str(tmp_path / "dummy"), os.O_RDWR | os.O_CREAT, 0o600)
    with patch(
        "zipsr_adamw.distributed.iouring_fdp.open_stream_file",
        return_value=(dummy_fd, False, False),
    ):
        fb2 = probe_iouring_fdp_capabilities(tmp_path)
        assert not fb2.odirect_ok
        assert fb2.recommended_backend == "pwrite_buffered"


def test_iouring_enter_eintr_and_partial_submit_loop() -> None:
    ring = object.__new__(IoUringRing)
    ring.ring_fd = 99
    calls: list[int] = []
    seq = [(-1, errno.EINTR), (2, 0), (-1, errno.EINTR), (3, 0)]

    class _FakeLibc:
        def syscall(self, _nr, _fd, to_sub, _min_c, _flags, _sig, _sz):
            calls.append(int(to_sub.value))
            rc, err = seq.pop(0)
            if rc < 0:
                ctypes.set_errno(err)
            return rc

    ring._libc = _FakeLibc()
    with patch(
        "zipsr_adamw.distributed.iouring_fdp.ctypes.get_errno", side_effect=lambda: errno.EINTR
    ):
        got = ring._enter(5, 5, 1)
    assert got == 5
    assert calls == [5, 5, 3, 3]


@pytest.mark.parametrize("m_codebook", ["nf4", "dyn_signed"])
def test_async_dcp_roundtrip_bit_exact_both_codebooks(tmp_path: Path, m_codebook: str) -> None:
    torch.manual_seed(77)
    model = nn.Sequential(
        nn.Linear(256, 128, bias=False).to(torch.bfloat16),
        nn.Linear(128, 256, bias=False).to(torch.bfloat16),
    )
    opt = ZipSRAdamW(
        model,
        lr=1e-3,
        mode="bf16_int8_kahan",
        m_codebook=m_codebook,
        use_triton=False,
        global_seed=13,
    )
    x = torch.randn(4, 256, dtype=torch.bfloat16)
    model(x).float().sum().backward()
    opt.step()

    ref_w = [p.detach().clone() for p in model.parameters()]
    ref_st = [
        {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in opt.state[p].items()}
        for p in model.parameters()
    ]

    ckpt_dir = tmp_path / f"ckpt_{m_codebook}"
    adapter = AsyncZipSRCheckpointAdapter(model, opt, use_pinned_mem=False)
    try:
        with ZipSRIOUringFDPStorageWriter(ckpt_dir) as writer:
            handle = adapter.async_save(ckpt_dir, storage_writer=writer)
            handle.result()
            stats = writer.stats
    finally:
        adapter.close()

    assert stats.cqe_errors == 0
    assert (ckpt_dir / ".metadata").is_file()
    meta_doc = json.loads((ckpt_dir / ".metadata").read_text(encoding="utf-8"))
    assert meta_doc["schema"] == "zipsr.fdp.dcp.v1"
    assert not (ckpt_dir / ".metadata.tmp").exists()
    assert "HOT_WEIGHTS" in stats.stream_bytes_by_class
    assert "OPT_STATE_4BIT" in stats.stream_bytes_by_class

    for zslab in ckpt_dir.glob("*.zslab"):
        assert zslab.stat().st_size % ODIRECT_ALIGNMENT_BYTES == 0

    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
            for k, v in opt.state[p].items():
                if isinstance(v, torch.Tensor):
                    v.zero_()
                elif isinstance(v, int):
                    opt.state[p][k] = 0

    adapter2 = AsyncZipSRCheckpointAdapter(model, opt, use_pinned_mem=False)
    try:
        with ZipSRIOUringFDPStorageReader(ckpt_dir) as reader:
            adapter2.load(ckpt_dir, storage_reader=reader, no_dist=True)
            assert reader.stats.cqe_errors == 0
    finally:
        adapter2.close()

    assert opt.m_codebook == m_codebook
    for p, rw, rs in zip(model.parameters(), ref_w, ref_st, strict=True):
        assert torch.equal(p, rw)
        for k, rv in rs.items():
            if isinstance(rv, torch.Tensor):
                assert torch.equal(opt.state[p][k], rv), f"{m_codebook} mismatch on {k}"
            else:
                assert opt.state[p][k] == rv


def test_coalesced_unaligned_slab_views_roundtrip_and_fd_hygiene(tmp_path: Path) -> None:
    base = torch.arange(0, 16384, dtype=torch.uint8)
    state_w = {
        "layer.weight": base[16 : 16 + 500],
        "layer.bias": base[256 : 256 + 100],
        "opt.state.0.m_q": base[1024 : 1024 + 257],
        "opt.state.0.v_scale": base[2064 : 2064 + 64].view(torch.float32),
        "ema.shadows.layer": base[4112 : 4112 + 300],
        "meta_tag": {"step": 7, "codebook": "dyn_signed"},
    }
    ckpt_dir = tmp_path / "coalesced"
    fd_before = _count_open_fds()
    for _ in range(5):
        with ZipSRIOUringFDPStorageWriter(ckpt_dir) as writer:
            dcp.save(state_w, checkpoint_id=ckpt_dir, storage_writer=writer, no_dist=True)
            assert writer.stats.cqe_errors == 0
            assert set(writer.stats.stream_bytes_by_class.keys()) >= {
                "HOT_WEIGHTS",
                "OPT_STATE_4BIT",
                "EMA_AND_COLD",
                "METADATA",
            }
        state_r = {
            "layer.weight": torch.zeros_like(state_w["layer.weight"]),
            "layer.bias": torch.zeros_like(state_w["layer.bias"]),
            "opt.state.0.m_q": torch.zeros_like(state_w["opt.state.0.m_q"]),
            "opt.state.0.v_scale": torch.zeros_like(state_w["opt.state.0.v_scale"]),
            "ema.shadows.layer": torch.zeros_like(state_w["ema.shadows.layer"]),
            "meta_tag": {"step": 0, "codebook": ""},
        }
        with ZipSRIOUringFDPStorageReader(ckpt_dir) as reader:
            dcp.load(state_r, checkpoint_id=ckpt_dir, storage_reader=reader, no_dist=True)
            assert reader.stats.cqe_errors == 0
        for k in (
            "layer.weight",
            "layer.bias",
            "opt.state.0.m_q",
            "opt.state.0.v_scale",
            "ema.shadows.layer",
        ):
            assert torch.equal(state_r[k], state_w[k]), f"mismatch on {k}"
        assert state_r["meta_tag"] == {"step": 7, "codebook": "dyn_signed"}
    fd_after = _count_open_fds()
    if fd_before >= 0 and fd_after >= 0:
        assert fd_after == fd_before, f"fd leak detected: before={fd_before} after={fd_after}"


def test_rofs_cross_mode_streaming_and_tampered_metadata_guards(tmp_path: Path) -> None:
    # 1. Cross-mode write (prefer_odirect=False) -> read (prefer_odirect=True), plus > chunk_bytes stream.
    ckpt_dir = tmp_path / "cross_mode"
    big = torch.arange(0, 65536, dtype=torch.float32).reshape(256, 256)
    with ZipSRIOUringFDPStorageWriter(
        ckpt_dir,
        prefer_iouring=False,
        prefer_odirect=False,
        chunk_bytes=8192,
        staging_buffer_bytes=16384,
    ) as writer:
        dcp.save({"w": big}, checkpoint_id=ckpt_dir, storage_writer=writer, no_dist=True)

    # 2. Mark checkpoint dir 0o555 (ROFS) and load with prefer_odirect=True.
    orig_mode = stat.S_IMODE(ckpt_dir.stat().st_mode)
    ckpt_dir.chmod(0o555)
    try:
        dst = {"w": torch.zeros_like(big)}
        with ZipSRIOUringFDPStorageReader(ckpt_dir, prefer_odirect=True, chunk_bytes=8192) as rdr:
            dcp.load(dst, checkpoint_id=ckpt_dir, storage_reader=rdr, no_dist=True)
        assert torch.equal(dst["w"], big)
    finally:
        ckpt_dir.chmod(orig_mode)

    # 3. Non-JSON planner_data must fail closed with TypeError.
    with pytest.raises(TypeError, match="pickle disabled"):
        _encode_metadata_json(Metadata(state_dict_metadata={}, planner_data={"bad": object()}))

    # 4. Anti-ZipSlip + symlink checks.
    for bad_name in ("../escape.zslab", "sub/a.zslab", "..", "", "a\\b.zslab", "a\x00b"):
        with pytest.raises(ValueError):
            _safe_slab_path(ckpt_dir, bad_name)

    # 5. Tampered .metadata ZipSlip and unpadded_nbytes mismatch rejected without memmove.
    meta_path = ckpt_dir / ".metadata"
    doc = json.loads(meta_path.read_text(encoding="utf-8"))
    doc_zip = json.loads(json.dumps(doc))
    doc_zip["storage_data"][0]["locator"]["file"] = "../escape.zslab"
    meta_path.write_text(json.dumps(doc_zip), encoding="utf-8")
    with (
        patch("zipsr_adamw.distributed.dcp_fdp_writer.ctypes.memmove") as mm_spy,
        pytest.raises(ValueError, match="path traversal"),
        ZipSRIOUringFDPStorageReader(ckpt_dir) as rdr_z,
    ):
        rdr_z.read_metadata()
    assert mm_spy.call_count == 0

    doc_sz = json.loads(json.dumps(doc))
    doc_sz["storage_data"][0]["locator"]["unpadded_nbytes"] += 4
    meta_path.write_text(json.dumps(doc_sz), encoding="utf-8")
    with (
        patch("zipsr_adamw.distributed.dcp_fdp_writer.ctypes.memmove") as mm_spy2,
        pytest.raises(ValueError, match="unpadded_nbytes mismatch"),
        ZipSRIOUringFDPStorageReader(ckpt_dir) as rdr_s,
    ):
        rdr_s.read_metadata()
    assert mm_spy2.call_count == 0


def test_torn_write_crash_preserves_prior_committed_checkpoint(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "crash_ckpt"
    sd_v1 = {"w": torch.full((4096,), 1.25, dtype=torch.bfloat16)}
    with ZipSRIOUringFDPStorageWriter(ckpt_dir) as w1:
        dcp.save(sd_v1, checkpoint_id=ckpt_dir, storage_writer=w1, no_dist=True)
    v1_files = {p.name for p in ckpt_dir.iterdir()}

    sd_v2 = {"w": torch.full((4096,), -9.5, dtype=torch.bfloat16)}
    with (
        patch(
            "zipsr_adamw.distributed.dcp_fdp_writer.os.replace", side_effect=OSError("power loss")
        ),
        pytest.raises((OSError, CheckpointException), match="power loss"),
        ZipSRIOUringFDPStorageWriter(ckpt_dir) as w2,
    ):
        dcp.save(sd_v2, checkpoint_id=ckpt_dir, storage_writer=w2, no_dist=True)

    # Orphan .metadata.tmp must be cleaned up on failed finish().
    assert not (ckpt_dir / ".metadata.tmp").exists()
    for p in ckpt_dir.iterdir():
        if p.name not in v1_files and p.suffix == ".zslab":
            p.write_bytes(b"\xff" * 128)

    sd_load = {"w": torch.zeros((4096,), dtype=torch.bfloat16)}
    with ZipSRIOUringFDPStorageReader(ckpt_dir) as reader:
        dcp.load(sd_load, checkpoint_id=ckpt_dir, storage_reader=reader, no_dist=True)
    assert torch.equal(sd_load["w"], sd_v1["w"])


def _two_rank_dcp_worker(rank: int, world_size: int, init_file: str, ckpt_dir: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        from torch.distributed.tensor import DTensor, Shard, init_device_mesh

        mesh = init_device_mesh("cpu", (world_size,))
        full = torch.arange(0, 2048, dtype=torch.bfloat16).reshape(16, 128)
        local = full.chunk(world_size, dim=0)[rank].contiguous()
        dt = DTensor.from_local(local, mesh, [Shard(0)])
        sd = {"model.w": dt}
        with ZipSRIOUringFDPStorageWriter(ckpt_dir) as writer:
            dcp.save(sd, checkpoint_id=ckpt_dir, storage_writer=writer)
        dist.barrier()

        dt_load = DTensor.from_local(torch.zeros_like(local), mesh, [Shard(0)])
        sd_r = {"model.w": dt_load}
        with ZipSRIOUringFDPStorageReader(ckpt_dir) as reader:
            dcp.load(sd_r, checkpoint_id=ckpt_dir, storage_reader=reader)
        assert torch.equal(sd_r["model.w"].to_local(), local)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_save_load_and_2to1_reshard(tmp_path: Path) -> None:
    init_file = tmp_path / "pg_init"
    ckpt_dir = tmp_path / "dist_ckpt"
    mp.spawn(
        _two_rank_dcp_worker,
        args=(2, str(init_file), str(ckpt_dir)),
        nprocs=2,
        join=True,
    )
    # 2 -> 1 resharded load onto plain full tensor.
    expected = torch.arange(0, 2048, dtype=torch.bfloat16).reshape(16, 128)
    dst_full = {"model.w": torch.zeros_like(expected)}
    with ZipSRIOUringFDPStorageReader(ckpt_dir) as reader:
        dcp.load(dst_full, checkpoint_id=ckpt_dir, storage_reader=reader, no_dist=True)
    assert torch.equal(dst_full["model.w"], expected)
