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
"""CPU unit tests for `v0.2.8` patch `6` gap-closure pack (Gaps A, B, C)."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed.checkpoint as dcp
import torch.nn as nn

from zipsr_adamw.core.plugin import ZipSRPlugin
from zipsr_adamw.distributed.async_dcp import AsyncZipSRCheckpointAdapter
from zipsr_adamw.distributed.dcp_fdp_writer import (
    ZipSRFDPStorageReader,
    ZipSRFDPStorageWriter,
    ZipSRIOUringFDPStorageReader,
    ZipSRIOUringFDPStorageWriter,
)
from zipsr_adamw.distributed.iouring_fdp import (
    AlignedBuffer,
    FDPStreamClass,
    get_system_page_alignment,
    probe_device_io_alignment,
    read_aligned_buffer,
    validate_io_alignment,
    write_aligned_buffer,
)
from zipsr_adamw.kernels import backend
from zipsr_adamw.optim import ZipSRAdamW
from zipsr_adamw.runtime import NonFiniteGradGuard, attach_nonfinite_grad_guard
from zipsr_adamw.runtime.fp8_cache import (
    attach_te_fp8_epilogue,
    attach_torchao_fp8_epilogue,
)


class _DummyStat:
    def __init__(self, st_dev: int) -> None:
        self.st_dev = st_dev


def _make_fake_sysfs(
    root: Path,
    major: int,
    minor: int,
    *,
    optimal_io_size: str | None = None,
    physical_block_size: str | None = None,
    partition_parent: str | None = None,
) -> Path:
    if partition_parent is not None:
        parent_q = root / partition_parent / "queue"
        parent_q.mkdir(parents=True, exist_ok=True)
        dev_link = root / f"{major}:{minor}"
        dev_target = root / partition_parent / f"{partition_parent}p1"
        dev_target.mkdir(parents=True, exist_ok=True)
        dev_link.symlink_to(dev_target)
        q_dir = parent_q
    else:
        q_dir = root / f"{major}:{minor}" / "queue"
        q_dir.mkdir(parents=True, exist_ok=True)
    if optimal_io_size is not None:
        (q_dir / "optimal_io_size").write_text(optimal_io_size, encoding="utf-8")
    if physical_block_size is not None:
        (q_dir / "physical_block_size").write_text(physical_block_size, encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# Gap A: Adaptive 16/32KB IU IO alignment
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_align", [0, -4096, 512, 2048, 6144, 12288, 24576, True, False, "4096"]
)
def test_validate_io_alignment_rejects_invalid(bad_align: Any) -> None:
    with pytest.raises(ValueError, match="io_align"):
        validate_io_alignment(bad_align)


@pytest.mark.parametrize(
    ("opt_sz", "phys_sz", "partition", "expected"),
    [
        ("16384", "4096", None, 16384),
        ("32768", "4096", None, 32768),
        ("0", "16384", None, 16384),
        ("512", "512", None, 4096),
        ("131072", "4096", None, 65536),
        ("24576", "4096", None, 32768),
        ("32768", "4096", "nvme0n1", 32768),
        ("bad", "16384", None, 16384),
    ],
)
def test_probe_device_io_alignment_sysfs_matrix(
    tmp_path: Path,
    opt_sz: str,
    phys_sz: str,
    partition: str | None,
    expected: int,
) -> None:
    sysfs = _make_fake_sysfs(
        tmp_path / "sys_dev_block",
        259,
        1,
        optimal_io_size=opt_sz,
        physical_block_size=phys_sz,
        partition_parent=partition,
    )
    target = tmp_path / "uncreated_nested" / "ckpt"
    orig_stat = os.stat

    def _fake_stat(p: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(p) == tmp_path:
            return _DummyStat(0)
        return orig_stat(p, *args, **kwargs)

    with (
        patch("zipsr_adamw.distributed.iouring_fdp.os.stat", side_effect=_fake_stat),
        patch("zipsr_adamw.distributed.iouring_fdp.os.major", return_value=259),
        patch("zipsr_adamw.distributed.iouring_fdp.os.minor", return_value=1),
    ):
        got = probe_device_io_alignment(target, _sysfs_root=sysfs, _system="Linux")
    assert got == max(expected, get_system_page_alignment())


def test_probe_device_io_alignment_fallbacks(tmp_path: Path) -> None:
    page = get_system_page_alignment()
    assert probe_device_io_alignment(tmp_path, _system="Darwin") == page
    assert (
        probe_device_io_alignment(tmp_path, _sysfs_root=tmp_path / "missing", _system="Linux")
        == page
    )
    with patch("zipsr_adamw.distributed.iouring_fdp.os.stat", side_effect=OSError("boom")):
        assert probe_device_io_alignment(tmp_path, _system="Linux") == page


@pytest.mark.parametrize("align", [4096, 16384, 32768, 65536])
def test_aligned_buffer_guarantees_alignment_and_roundtrip(align: int) -> None:
    with AlignedBuffer(align * 2, align=align) as buf:
        assert buf.addr % align == 0
        assert buf.size >= align * 2
        payload = bytes((i * 13 + 7) & 0xFF for i in range(1234))
        buf.write_bytes(0, payload)
        buf.zero_range(100, 200)
        out = buf.read_bytes(0, len(payload))
        assert out[:100] == payload[:100]
        assert out[100:200] == b"\x00" * 100
        assert out[200:] == payload[200:]


def test_write_and_read_aligned_buffer_io_align_checks(tmp_path: Path) -> None:
    fpath = tmp_path / "slab.bin"
    payload = bytes((i * 7 + 3) & 0xFF for i in range(32768))
    fd = os.open(str(fpath), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with AlignedBuffer(32768, align=32768) as wbuf:
            wbuf.write_bytes(0, payload)
            with pytest.raises(ValueError, match="io_align"):
                write_aligned_buffer(
                    fd,
                    wbuf,
                    0,
                    32768,
                    stream_class=FDPStreamClass.HOT_WEIGHTS,
                    ring=None,
                    use_odirect=False,
                    io_align=12288,
                )
            with pytest.raises(ValueError, match="16384B alignment"):
                write_aligned_buffer(
                    fd,
                    wbuf,
                    0,
                    8192,
                    stream_class=FDPStreamClass.HOT_WEIGHTS,
                    ring=None,
                    use_odirect=True,
                    io_align=16384,
                )
            w = write_aligned_buffer(
                fd,
                wbuf,
                0,
                32768,
                stream_class=FDPStreamClass.HOT_WEIGHTS,
                ring=None,
                use_odirect=False,
                io_align=16384,
            )
            assert w == 32768

        with AlignedBuffer(32768, align=32768) as rbuf:
            with pytest.raises(ValueError, match="32768B alignment"):
                read_aligned_buffer(
                    fd,
                    rbuf,
                    0,
                    16384,
                    ring=None,
                    use_odirect=True,
                    io_align=32768,
                )
            r = read_aligned_buffer(
                fd,
                rbuf,
                0,
                32768,
                ring=None,
                use_odirect=False,
                io_align=32768,
            )
            assert r == 32768
            assert rbuf.read_bytes(0, 32768) == payload
    finally:
        os.close(fd)


@pytest.mark.parametrize("io_align", [4096, 16384, 32768])
def test_dcp_fdp_roundtrip_and_auto_reader_match(tmp_path: Path, io_align: int) -> None:
    assert ZipSRFDPStorageWriter is ZipSRIOUringFDPStorageWriter
    assert ZipSRFDPStorageReader is ZipSRIOUringFDPStorageReader

    ckpt_dir = tmp_path / f"ckpt_{io_align}"
    src_state = {
        "layer.weight": torch.randn(37, 29, dtype=torch.bfloat16),
        "opt.state.m_q": torch.randint(0, 255, (1025,), dtype=torch.uint8),
        "ema.shadow": torch.randn(19, 17, dtype=torch.float32),
        "meta_blob": {"step": 7, "tag": f"a{io_align}"},
    }
    with ZipSRFDPStorageWriter(
        ckpt_dir,
        prefer_iouring=False,
        prefer_odirect=False,
        io_alignment_bytes=io_align,
        chunk_bytes=65536,
        staging_buffer_bytes=131072,
    ) as writer:
        assert writer.io_alignment_bytes == io_align
        dcp.save(src_state, checkpoint_id=str(ckpt_dir), storage_writer=writer, no_dist=True)

    meta_doc = json.loads((ckpt_dir / ".metadata").read_text(encoding="utf-8"))
    assert meta_doc["io_alignment_bytes"] == io_align

    # Default reader (io_alignment_bytes=4096) automatically matches writer's persisted alignment.
    dst_state: dict[str, Any] = {
        "layer.weight": torch.zeros_like(src_state["layer.weight"]),
        "opt.state.m_q": torch.zeros_like(src_state["opt.state.m_q"]),
        "ema.shadow": torch.zeros_like(src_state["ema.shadow"]),
        "meta_blob": {"step": 0, "tag": ""},
    }
    with ZipSRFDPStorageReader(
        ckpt_dir,
        prefer_iouring=False,
        prefer_odirect=False,
        chunk_bytes=65536,
    ) as reader:
        dcp.load(dst_state, checkpoint_id=str(ckpt_dir), storage_reader=reader, no_dist=True)
        assert reader.io_alignment_bytes == io_align

    for k in ("layer.weight", "opt.state.m_q", "ema.shadow"):
        assert torch.equal(dst_state[k], src_state[k])
    assert dst_state["meta_blob"] == src_state["meta_blob"]


def test_dcp_fdp_auto_alignment_and_async_adapter_validation(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "ckpt_auto"
    with patch(
        "zipsr_adamw.distributed.dcp_fdp_writer.probe_device_io_alignment", return_value=32768
    ):
        with ZipSRFDPStorageWriter(
            ckpt_dir, prefer_iouring=False, prefer_odirect=False, io_alignment_bytes="auto"
        ) as writer:
            assert writer.io_alignment_bytes == 32768
            assert writer.chunk_bytes % 32768 == 0
            assert writer.staging_buffer_bytes % 32768 == 0
            dcp.save(
                {"w": torch.randn(16, 32, dtype=torch.bfloat16)},
                checkpoint_id=str(ckpt_dir),
                storage_writer=writer,
                no_dist=True,
            )

    with pytest.raises(ValueError, match="io_align"):
        ZipSRFDPStorageWriter(tmp_path / "bad", io_alignment_bytes=12288)

    model = nn.Linear(32, 32, bias=False).to(torch.bfloat16)
    opt = ZipSRAdamW(model.parameters(), lr=1e-3, use_triton=False, warn_untagged_params=False)
    adapter = AsyncZipSRCheckpointAdapter(
        model,
        opt,
        use_pinned_mem=False,
        storage_backend="iouring_fdp",
        fdp_kwargs={"io_alignment_bytes": 16384},
    )
    adapter.close()
    with pytest.raises(ValueError, match="io_align"):
        AsyncZipSRCheckpointAdapter(
            model,
            opt,
            use_pinned_mem=False,
            storage_backend="iouring_fdp",
            fdp_kwargs={"io_alignment_bytes": 6144},
        )


# ---------------------------------------------------------------------------
# Gap B: Bare ZipSRAdamW.step() NonFiniteGradGuard circuit breaker
# ---------------------------------------------------------------------------


def _snapshot_param_and_state(p: torch.Tensor, opt: ZipSRAdamW) -> tuple[bytes, dict[str, Any]]:
    w_bytes = bytes(p.detach().contiguous().view(torch.uint8).flatten().tolist())
    st_snap: dict[str, Any] = {}
    st = opt.state.get(p)
    if st is not None:
        for k, v in st.items():
            if isinstance(v, torch.Tensor):
                st_snap[k] = bytes(v.detach().contiguous().view(torch.uint8).flatten().tolist())
            else:
                st_snap[k] = v
    return w_bytes, st_snap


def test_nonfinite_grad_guard_skips_nan_inf_and_resumes() -> None:
    torch.manual_seed(0)
    w = nn.Parameter(torch.randn(16, 16, dtype=torch.bfloat16))
    opt = ZipSRAdamW([w], lr=1e-2, use_triton=False, warn_untagged_params=False)
    guard = attach_nonfinite_grad_guard(opt)
    assert isinstance(guard, NonFiniteGradGuard)
    assert isinstance(guard, ZipSRPlugin)

    # Step 1: normal finite step initializes optimizer state.
    w.grad = torch.randn_like(w) * 0.1
    opt.step()
    assert opt._global_step == 1
    assert guard.checked_steps == 1 and guard.skipped_steps == 0 and guard.consecutive_skips == 0
    w_snap, st_snap = _snapshot_param_and_state(w, opt)

    # Step 2: NaN gradient -> exact 0-byte change to weights, state, and _global_step.
    w.grad = torch.randn_like(w)
    w.grad[3, 7] = float("nan")
    ret = opt.step(closure=lambda: 1.5)
    assert ret == 1.5
    assert opt._global_step == 1
    w_after, st_after = _snapshot_param_and_state(w, opt)
    assert w_after == w_snap
    assert st_after == st_snap
    assert guard.skipped_steps == 1 and guard.consecutive_skips == 1
    assert guard.last_skipped_step == 2

    # Step 3: +Inf gradient -> still skipped cleanly.
    w.grad = torch.zeros_like(w)
    w.grad[0, 0] = float("inf")
    opt.step()
    assert opt._global_step == 1
    assert _snapshot_param_and_state(w, opt) == (w_snap, st_snap)
    assert guard.skipped_steps == 2 and guard.consecutive_skips == 2

    # Step 4: NaN scalar tensor loss from closure -> skipped cleanly.
    w.grad = torch.randn_like(w) * 0.05
    opt.step(closure=lambda: torch.tensor(float("nan")))
    assert opt._global_step == 1
    assert _snapshot_param_and_state(w, opt) == (w_snap, st_snap)
    assert guard.skipped_steps == 3 and guard.consecutive_skips == 3

    # Step 5: large finite FP32 gradient (1e20) must NOT false-trigger.
    w_f32 = nn.Parameter(torch.ones(8, 8, dtype=torch.float32))
    opt_f32 = ZipSRAdamW([w_f32], lr=1e-6, use_triton=False, warn_untagged_params=False)
    g_f32 = attach_nonfinite_grad_guard(opt_f32)
    w_f32.grad = torch.full_like(w_f32, 1e20)
    opt_f32.step()
    assert opt_f32._global_step == 1 and g_f32.skipped_steps == 0

    # Step 6: normal gradient resumes training and resets consecutive_skips.
    w.grad = torch.randn_like(w) * 0.1
    opt.step()
    assert opt._global_step == 2
    assert guard.consecutive_skips == 0
    assert _snapshot_param_and_state(w, opt)[0] != w_snap


def test_nonfinite_grad_guard_capturable_zero_maxskips_and_statedict() -> None:
    # capturable=True at optimizer level fails closed.
    w1 = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    opt_cap = ZipSRAdamW(
        [w1], lr=1e-3, capturable=True, use_triton=False, warn_untagged_params=False
    )
    with pytest.raises(ValueError, match="capturable=True"):
        attach_nonfinite_grad_guard(opt_cap)
    assert opt_cap.get_plugin("nonfinite_grad_guard") is None

    # capturable=True at param-group level fails closed.
    w2 = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    opt_gcap = ZipSRAdamW(
        [{"params": [w2], "capturable": True}],
        lr=1e-3,
        use_triton=False,
        warn_untagged_params=False,
    )
    with pytest.raises(ValueError, match="capturable=True"):
        opt_gcap.register_plugin(NonFiniteGradGuard())
    assert opt_gcap.get_plugin("nonfinite_grad_guard") is None

    # zero_poisoned_grads=True + max_consecutive_skips=2 + state_dict round-trip.
    w3 = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    opt3 = ZipSRAdamW([w3], lr=1e-3, use_triton=False, warn_untagged_params=False)
    g3 = attach_nonfinite_grad_guard(opt3, zero_poisoned_grads=True, max_consecutive_skips=2)

    w3.grad = torch.full_like(w3, float("nan"))
    opt3.step()
    assert opt3._global_step == 0
    assert torch.count_nonzero(w3.grad).item() == 0
    assert g3.skipped_steps == 1 and g3.consecutive_skips == 1

    saved = g3.state_dict()
    g_reloaded = NonFiniteGradGuard()
    g_reloaded.load_state_dict(saved)
    assert g_reloaded.state_dict() == saved
    opt3.register_plugin(g_reloaded)

    w3.grad = torch.full_like(w3, float("inf"))
    with pytest.raises(FloatingPointError, match="max_consecutive_skips=2"):
        opt3.step()
    assert opt3._global_step == 0
    assert g_reloaded.skipped_steps == 2 and g_reloaded.consecutive_skips == 2


# ---------------------------------------------------------------------------
# Gap C: sm_100 launch env overrides & D < 2048 MXFP8 warning
# ---------------------------------------------------------------------------


def test_backend_profile_sm100_defaults_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_cache = dict(backend._BACKEND_PROFILE_CACHE)
    try:
        backend._BACKEND_PROFILE_CACHE.clear()
        for var in ("ZIPSR_TRITON_NUM_WARPS", "ZIPSR_TRITON_NUM_STAGES", "ZIPSR_TRITON_BPP"):
            monkeypatch.delenv(var, raising=False)
        with (
            patch.object(backend.torch.version, "hip", None),
            patch.object(backend.torch.cuda, "get_device_capability", return_value=(10, 0)),
        ):
            prof_def = backend.resolve_backend_profile("cuda:0")
            assert prof_def.num_warps == 1
            assert prof_def.num_stages == 1
            assert prof_def.blocks_per_program == 8
            assert prof_def.blocks_per_program_mt == 8

            monkeypatch.setenv("ZIPSR_TRITON_NUM_WARPS", "4")
            monkeypatch.setenv("ZIPSR_TRITON_NUM_STAGES", "3")
            monkeypatch.setenv("ZIPSR_TRITON_BPP", "16")
            prof_ovr = backend.resolve_backend_profile("cuda:0")
            assert prof_ovr.num_warps == 4
            assert prof_ovr.num_stages == 3
            assert prof_ovr.blocks_per_program == 16
            assert prof_ovr.blocks_per_program_mt == 16

            # Cache isolation: removing env returns default without manual cache clear.
            for var in ("ZIPSR_TRITON_NUM_WARPS", "ZIPSR_TRITON_NUM_STAGES", "ZIPSR_TRITON_BPP"):
                monkeypatch.delenv(var, raising=False)
            prof_def2 = backend.resolve_backend_profile("cuda:0")
            assert prof_def2 == prof_def

            for bad in ("0", "-2", "abc", "2.5"):
                monkeypatch.setenv("ZIPSR_TRITON_NUM_WARPS", bad)
                with pytest.raises(ValueError, match="ZIPSR_TRITON_NUM_WARPS"):
                    backend.resolve_backend_profile("cuda:0")
    finally:
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._BACKEND_PROFILE_CACHE.update(saved_cache)


class _FakeTELinear(nn.Module):
    def __init__(self, rows: int, cols: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(rows, cols, dtype=torch.bfloat16))
        self._fp8_workspaces = {"weight": object()}


class _FakeMXLinear(nn.Module):
    def __init__(self, rows: int, cols: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(rows, cols, dtype=torch.bfloat16))


def test_mxfp8_small_dim_warning_te_and_torchao() -> None:
    # TE: small dim warns once by default, silenced when warn_small_dim=False.
    m_small = _FakeTELinear(256, 256)
    o_small = ZipSRAdamW(
        m_small.parameters(), lr=1e-3, use_triton=False, warn_untagged_params=False
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        h = attach_te_fp8_epilogue(m_small, o_small, mode="mxfp8_ue8m0_rowwise")
    h.detach()
    assert any("2048" in str(w.message) and issubclass(w.category, UserWarning) for w in caught)

    with warnings.catch_warnings(record=True) as caught_silenced:
        warnings.simplefilter("always")
        h2 = attach_te_fp8_epilogue(
            m_small, o_small, mode="mxfp8_ue8m0_rowwise", warn_small_dim=False
        )
    h2.detach()
    assert not [w for w in caught_silenced if "2048" in str(w.message)]

    # TE: >= 2048 does NOT warn.
    m_big = _FakeTELinear(2048, 2048)
    o_big = ZipSRAdamW(m_big.parameters(), lr=1e-3, use_triton=False, warn_untagged_params=False)
    with warnings.catch_warnings(record=True) as caught_big:
        warnings.simplefilter("always")
        h3 = attach_te_fp8_epilogue(m_big, o_big, mode="mxfp8_ue8m0_rowwise")
    h3.detach()
    assert not [w for w in caught_big if "2048" in str(w.message)]

    # torchao: small dim warns on mxfp8_*, silent on warn_small_dim=False and non-mxfp8 fp8_rowwise.
    ao_small = _FakeMXLinear(128, 256)
    o_ao = ZipSRAdamW(ao_small.parameters(), lr=1e-3, use_triton=False, warn_untagged_params=False)
    with warnings.catch_warnings(record=True) as caught_ao:
        warnings.simplefilter("always")
        h_ao = attach_torchao_fp8_epilogue(
            ao_small,
            o_ao,
            mode="mxfp8_ue8m0_rowwise",
            allow_shadow_cache=True,
            module_predicate=lambda m: isinstance(m, _FakeMXLinear),
        )
    h_ao.detach()
    assert any("2048" in str(w.message) for w in caught_ao)

    with warnings.catch_warnings(record=True) as caught_ao_fp8:
        warnings.simplefilter("always")
        h_ao2 = attach_torchao_fp8_epilogue(
            ao_small,
            o_ao,
            mode="fp8_rowwise",
            allow_shadow_cache=True,
            module_predicate=lambda m: isinstance(m, _FakeMXLinear),
        )
    h_ao2.detach()
    assert not [w for w in caught_ao_fp8 if "2048" in str(w.message)]


# ---------------------------------------------------------------------------
# r2 Red-Team Regression Tests (P1-1, P1-2, P2)
# ---------------------------------------------------------------------------


class _PreRecorderPlugin:
    def __init__(self, name: str = "pre_recorder") -> None:
        self.name = name
        self.pre_calls: int = 0
        self.last_ctx: Any = None

    def on_attach(self, optimizer: Any) -> None:
        del optimizer

    def on_step_pre(self, optimizer: Any, step_ctx: Any) -> None:
        del optimizer
        self.pre_calls += 1
        self.last_ctx = step_ctx

    def on_param_post_step(
        self, optimizer: Any, param: Any, group: dict[str, Any], stats: Any
    ) -> None:
        del optimizer, param, group, stats

    def on_step_post(self, optimizer: Any, step_ctx: Any) -> None:
        del optimizer, step_ctx

    def state_dict(self) -> dict[str, Any]:
        return {"pre_calls": self.pre_calls}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.pre_calls = int(state.get("pre_calls", 0))

    def on_detach(self, optimizer: Any) -> None:
        del optimizer


def test_optim_step_raw_loss_complex_meta_capturable_no_sync() -> None:
    # Complex, meta, and grouped capturable=True scalar losses must never crash or call .item().
    orig_item = torch.Tensor.item
    for loss_obj, grouped_cap in (
        (torch.tensor(1.0 + 2.0j), False),
        (torch.empty((), device="meta"), False),
        (torch.tensor(3.5, dtype=torch.float32), True),
    ):
        w = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
        opt = ZipSRAdamW(
            [{"params": [w], "capturable": grouped_cap}],
            lr=1e-3,
            use_triton=False,
            warn_untagged_params=False,
        )
        rec = _PreRecorderPlugin()
        opt.register_plugin(rec)
        w.grad = torch.randn_like(w) * 0.01

        item_calls = 0

        def _spy_item(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            nonlocal item_calls
            item_calls += 1
            return orig_item(self_t, *args, **kwargs)

        with patch.object(torch.Tensor, "item", _spy_item):
            ret = opt.step(closure=lambda _l=loss_obj: _l)
        assert ret is loss_obj
        assert rec.pre_calls == 1
        assert rec.last_ctx.loss is None
        assert rec.last_ctx.metadata.get("raw_loss") is loss_obj
        assert item_calls == 0


def test_skip_step_short_circuits_subsequent_plugin_on_step_pre() -> None:
    w = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    opt = ZipSRAdamW([w], lr=1e-3, use_triton=False, warn_untagged_params=False)
    attach_nonfinite_grad_guard(opt)
    rec = _PreRecorderPlugin()
    opt.register_plugin(rec)

    w.grad = torch.full_like(w, float("nan"))
    opt.step()
    assert opt._global_step == 0
    assert rec.pre_calls == 0


def test_nonfinite_grad_guard_sparse_csr_and_float8_and_dynamic_capturable() -> None:
    from zipsr_adamw.runtime.grad_guard import _grads_all_finite, _zero_grads_inplace

    # sparse_csr finite vs NaN + zeroing.
    csr_ok = torch.tensor([[1.0, 0.0], [0.0, 2.0]], dtype=torch.float32).to_sparse_csr()
    csr_nan = torch.tensor([[1.0, 0.0], [0.0, float("nan")]], dtype=torch.float32).to_sparse_csr()
    assert _grads_all_finite([csr_ok]) is True
    assert _grads_all_finite([csr_nan]) is False
    _zero_grads_inplace([csr_nan])
    assert torch.count_nonzero(csr_nan.values()).item() == 0

    # float8_e4m3fn finite vs NaN + zeroing (native torch.isfinite raises NotImplementedError on CPU).
    fp8_ok = torch.tensor([1.0, -2.0], dtype=torch.float8_e4m3fn)
    fp8_nan = torch.tensor([1.0, float("nan")], dtype=torch.float8_e4m3fn)
    assert _grads_all_finite([fp8_ok]) is True
    assert _grads_all_finite([fp8_nan]) is False
    _zero_grads_inplace([fp8_nan])
    assert torch.count_nonzero(fp8_nan.to(dtype=torch.float32)).item() == 0

    # Dynamic capturable mutation after attach rolls back _global_step and raises ValueError.
    w = nn.Parameter(torch.randn(8, 8, dtype=torch.bfloat16))
    opt = ZipSRAdamW([w], lr=1e-3, use_triton=False, warn_untagged_params=False)
    attach_nonfinite_grad_guard(opt)
    opt.param_groups[0]["capturable"] = True
    w.grad = torch.randn_like(w) * 0.01
    with pytest.raises(ValueError, match="capturable=True"):
        opt.step()
    assert opt._global_step == 0


def test_dcp_fdp_auto_no_downgrade_explicit_warn_and_corrupt_meta_fail_closed(
    tmp_path: Path,
) -> None:
    # Write a 4096-aligned checkpoint; "auto" reader probing 16384 must NOT downgrade below 16384.
    ckpt_4k = tmp_path / "ckpt_4k"
    src = {"w": torch.randn(16, 16, dtype=torch.bfloat16)}
    with ZipSRFDPStorageWriter(
        ckpt_4k, prefer_iouring=False, prefer_odirect=False, io_alignment_bytes=4096
    ) as writer:
        dcp.save(src, checkpoint_id=str(ckpt_4k), storage_writer=writer, no_dist=True)

    dst = {"w": torch.zeros_like(src["w"])}
    with patch(
        "zipsr_adamw.distributed.dcp_fdp_writer.probe_device_io_alignment", return_value=16384
    ):
        with ZipSRFDPStorageReader(
            ckpt_4k, prefer_iouring=False, prefer_odirect=False, io_alignment_bytes="auto"
        ) as reader:
            dcp.load(dst, checkpoint_id=str(ckpt_4k), storage_reader=reader, no_dist=True)
            assert reader.io_alignment_bytes == 16384
    assert torch.equal(dst["w"], src["w"])

    # Write a 32768-aligned checkpoint; explicit reader with 8192 warns UserWarning.
    ckpt_32k = tmp_path / "ckpt_32k"
    with ZipSRFDPStorageWriter(
        ckpt_32k, prefer_iouring=False, prefer_odirect=False, io_alignment_bytes=32768
    ) as writer32:
        dcp.save(src, checkpoint_id=str(ckpt_32k), storage_writer=writer32, no_dist=True)

    dst32 = {"w": torch.zeros_like(src["w"])}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with ZipSRFDPStorageReader(
            ckpt_32k, prefer_iouring=False, prefer_odirect=False, io_alignment_bytes=8192
        ) as reader8:
            dcp.load(dst32, checkpoint_id=str(ckpt_32k), storage_reader=reader8, no_dist=True)
            assert reader8.io_alignment_bytes == 8192
    assert any("smaller than checkpoint manifest" in str(w.message) for w in caught)

    # Corrupt io_alignment_bytes fails closed in set_up_storage_reader().
    meta_path = ckpt_4k / ".metadata"
    doc = json.loads(meta_path.read_text(encoding="utf-8"))
    doc["io_alignment_bytes"] = 12288
    meta_path.write_text(json.dumps(doc), encoding="utf-8")
    from torch.distributed.checkpoint.metadata import Metadata

    with ZipSRFDPStorageReader(
        ckpt_4k, prefer_iouring=False, prefer_odirect=False, io_alignment_bytes=4096
    ) as reader_bad:
        with pytest.raises(ValueError, match="io_align"):
            reader_bad.set_up_storage_reader(Metadata(state_dict_metadata={}), is_coordinator=False)


def test_dcp_fdp_tail_read_reopens_buffered_fd_when_odirect_true(tmp_path: Path) -> None:
    from zipsr_adamw.distributed.dcp_fdp_writer import ZSlabLocator

    slab = tmp_path / "tail.zslab"
    payload = bytes((i * 19 + 5) & 0xFF for i in range(100))
    slab.write_bytes(payload)  # unpadded file_size=100 < read_end=4096
    loc = ZSlabLocator(
        file=slab.name,
        slab_offset=0,
        unpadded_nbytes=100,
        dtype=str(torch.uint8),
        shape=(100,),
        stream_class=int(FDPStreamClass.HOT_WEIGHTS),
        is_bytes=False,
    )
    odirect_sentinel_fd = 999991
    opened_flags: list[int] = []
    pread_fds: list[int] = []
    closed_fds: list[int] = []
    orig_open = os.open
    orig_pread = os.pread
    orig_close = os.close

    def _spy_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        opened_flags.append(flags)
        return orig_open(path, flags, *args, **kwargs)

    def _spy_pread(fd: int, n: int, off: int) -> bytes:
        pread_fds.append(fd)
        return orig_pread(fd, n, off)

    def _spy_close(fd: int) -> None:
        closed_fds.append(fd)
        orig_close(fd)

    with ZipSRFDPStorageReader(tmp_path, prefer_iouring=False, prefer_odirect=True) as reader:
        with (
            AlignedBuffer(4096, align=4096) as buf,
            patch("zipsr_adamw.distributed.dcp_fdp_writer.os.open", side_effect=_spy_open),
            patch("zipsr_adamw.distributed.dcp_fdp_writer.os.pread", side_effect=_spy_pread),
            patch("zipsr_adamw.distributed.dcp_fdp_writer.os.close", side_effect=_spy_close),
        ):
            out = reader._read_tensor_streaming(
                odirect_sentinel_fd,
                slab,
                loc,
                torch.uint8,
                used_odirect=True,
                file_size=100,
                buf=buf,
                key="tail",
            )
    assert bytes(out.tolist()) == payload
    assert opened_flags == [os.O_RDONLY]
    assert pread_fds and odirect_sentinel_fd not in pread_fds
    assert len(closed_fds) == 1 and closed_fds[0] == pread_fds[0]


def test_probe_device_io_alignment_absolute_symlink_to_missing_child(tmp_path: Path) -> None:
    real_mount = tmp_path / "real_mount"
    real_mount.mkdir()
    missing_target = real_mount / "nonexistent_ckpt_dir"
    link_path = tmp_path / "abs_symlink"
    link_path.symlink_to(missing_target)
    sysfs = _make_fake_sysfs(
        tmp_path / "sys_dev_block",
        259,
        7,
        optimal_io_size="32768",
        physical_block_size="4096",
    )
    orig_stat = os.stat

    def _fake_stat(p: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(p) == real_mount:
            return _DummyStat(0)
        return orig_stat(p, *args, **kwargs)

    with (
        patch("zipsr_adamw.distributed.iouring_fdp.os.stat", side_effect=_fake_stat),
        patch("zipsr_adamw.distributed.iouring_fdp.os.major", return_value=259),
        patch("zipsr_adamw.distributed.iouring_fdp.os.minor", return_value=7),
    ):
        got = probe_device_io_alignment(link_path, _sysfs_root=sysfs, _system="Linux")
    assert got == max(32768, get_system_page_alignment())


@pytest.mark.parametrize("bad_warps", ["3", "5", "6"])
def test_backend_profile_num_warps_rejects_non_power_of_two(
    monkeypatch: pytest.MonkeyPatch, bad_warps: str
) -> None:
    saved_cache = dict(backend._BACKEND_PROFILE_CACHE)
    try:
        backend._BACKEND_PROFILE_CACHE.clear()
        monkeypatch.setenv("ZIPSR_TRITON_NUM_WARPS", bad_warps)
        with pytest.raises(ValueError, match="power of 2"):
            backend.resolve_backend_profile("cuda:0")
    finally:
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._BACKEND_PROFILE_CACHE.update(saved_cache)
