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
"""Zero-binary golden checkpoint compatibility and fail-closed schema tests."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

from zipsr_adamw import HostPolyakEMA, ZipSRAdamW
from zipsr_adamw.distributed.state_subclass import ZipSRState4Bit

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
MAX_JSON_BYTES = 262_144
BANNED_BINARY_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".whl", ".so", ".pkl")

_DTYPE_MAP: dict[str, torch.dtype] = {
    "bool": torch.bool,
    "uint8": torch.uint8,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def _decode_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        if obj.get("__zipsr_tensor__"):
            dtype = _DTYPE_MAP[obj["dtype"]]
            shape = tuple(int(d) for d in obj["shape"])
            raw = bytes.fromhex(obj["raw_u8_hex"])
            if not raw:
                return torch.empty(shape, dtype=dtype)
            u8 = torch.tensor(list(raw), dtype=torch.uint8)
            return u8.view(dtype).reshape(shape).clone()
        if obj.get("__zipsr_state4bit__"):
            codes = _decode_obj(obj["codes"])
            scale = _decode_obj(obj["scale"])
            return ZipSRState4Bit(
                codes=codes,
                scale=scale,
                kind=str(obj["kind"]),
                shape=tuple(int(d) for d in obj["shape"]),
                block_size=int(obj["block_size"]),
            )
        if obj.get("__zipsr_dict__"):
            return {_decode_obj(k): _decode_obj(v) for k, v in obj["items"]}
        if obj.get("__zipsr_tuple__"):
            return tuple(_decode_obj(x) for x in obj["items"])
        return {k: _decode_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode_obj(x) for x in obj]
    return obj


class _TinyModel(nn.Module):
    def __init__(self, *, with_moe: bool) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=False).to(torch.bfloat16)
        self.norm = nn.LayerNorm(16).to(torch.float32)
        if with_moe:
            self.experts = nn.Parameter(torch.randn(2, 16, 16, dtype=torch.bfloat16))


def _load_manifest() -> list[dict[str, Any]]:
    manifest = json.loads((FIXTURES_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    return list(manifest["fixtures"])


def _materialize_and_reload(entry: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    raw_json = json.loads((FIXTURES_DIR / entry["filename"]).read_text(encoding="utf-8"))
    decoded = {
        "producer_version": raw_json["producer_version"],
        "mode": raw_json["mode"],
        "include_moe": bool(raw_json["include_moe"]),
        "include_rms": bool(raw_json["include_rms"]),
        "expert_chunked_3d": bool(raw_json.get("expert_chunked_3d", False)),
        "ema_mode": str(raw_json.get("ema_mode", "ema")),
        "model": _decode_obj(raw_json["model"]),
        "optimizer": _decode_obj(raw_json["optimizer"]),
        "ema": _decode_obj(raw_json["ema"]),
        "ema_dcp": _decode_obj(raw_json["ema_dcp"]),
        "sample_state4bit": _decode_obj(raw_json["sample_state4bit"]),
    }
    pt_path = tmp_path / f"{entry['filename']}.pt"
    torch.save(decoded, pt_path)
    return torch.load(pt_path, map_location="cpu", weights_only=True)


def _assert_window_bufs_equal(actual: Any, ref: Any, ctx: str) -> None:
    if isinstance(ref, list):
        assert isinstance(actual, list) and len(actual) == len(ref), ctx
        for idx, (a_t, r_t) in enumerate(zip(actual, ref, strict=True)):
            diff = float((a_t.float() - r_t.float()).abs().max().item())
            assert diff == 0.0, f"{ctx}[{idx}] diff={diff}"
    elif ref is not None:
        diff = float((actual.float() - ref.float()).abs().max().item())
        assert diff == 0.0, f"{ctx} diff={diff}"


def test_golden_manifest_integrity_and_zero_binaries() -> None:
    bad_bins = sorted(
        p
        for p in FIXTURES_DIR.rglob("*")
        if p.is_file()
        and p.suffix.lower() in BANNED_BINARY_SUFFIXES
        and "kernel_parity" not in p.relative_to(FIXTURES_DIR).parts
    )
    assert bad_bins == [], f"Binary artifacts forbidden under tests/fixtures/: {bad_bins}"
    entries = _load_manifest()
    names = {e["filename"] for e in entries}
    assert {
        "golden_v013.json",
        "golden_v020.json",
        "golden_v021.json",
        "golden_v021_full.json",
    } <= names
    for entry in entries:
        fp = FIXTURES_DIR / entry["filename"]
        assert fp.is_file()
        data = fp.read_bytes()
        assert len(data) == int(entry["file_bytes"])
        assert len(data) <= MAX_JSON_BYTES
        assert hashlib.sha256(data).hexdigest() == entry["file_sha256"]


@pytest.mark.parametrize("entry", _load_manifest(), ids=lambda e: e["filename"])
def test_golden_roundtrip_parity_and_2_steps(entry: dict[str, Any], tmp_path: Path) -> None:
    bundle = _materialize_and_reload(entry, tmp_path)
    with_moe = bundle["include_moe"]
    expert_3d = bundle["expert_chunked_3d"]
    model = _TinyModel(with_moe=with_moe)
    model.load_state_dict(bundle["model"])

    if entry.get("has_ema_grad_norm", False):
        from zipsr_adamw import build_zipsr_adamw

        opt = build_zipsr_adamw(
            model,
            lr=1e-3,
            mode=bundle["mode"],
            cast_2d_to_bf16=False,
            expert_chunked_3d=expert_3d,
            max_grad_norm=1.0,
            lagged_global_clip=True,
            lagged_clip_ema_beta=0.5,
        ).optimizer
        opt.min_numel = 128
    else:
        opt = ZipSRAdamW(
            model.parameters(),
            lr=1e-3,
            mode=bundle["mode"],
            min_numel=128,
            expert_chunked_3d=expert_3d,
        )
    saved_opt = bundle["optimizer"]
    opt.load_state_dict(saved_opt)

    saw_expert_steps = False
    saw_ema_gn = False
    for g_live, g_saved in zip(opt.param_groups, saved_opt["param_groups"], strict=True):
        for p_live, pid in zip(g_live["params"], g_saved["params"], strict=True):
            st_live = opt.state[p_live]
            st_saved = saved_opt["state"][pid]
            if "step" in st_saved:
                ls = (
                    int(st_live["step"].item())
                    if isinstance(st_live["step"], torch.Tensor)
                    else int(st_live["step"])
                )
                rs = (
                    int(st_saved["step"].item())
                    if isinstance(st_saved["step"], torch.Tensor)
                    else int(st_saved["step"])
                )
                assert ls == rs, f"{entry['filename']} step mismatch {ls} != {rs}"
            for key in (
                "m_q",
                "v_q",
                "m_scale",
                "v_scale",
                "kahan_i8",
                "exp_avg",
                "exp_avg_sq",
                "expert_steps",
                "ema_grad_norm",
                "ema_norm_step",
            ):
                if key in st_saved:
                    if key == "expert_steps":
                        saw_expert_steps = True
                    if key == "ema_grad_norm":
                        saw_ema_gn = True
                    diff = float((st_live[key].float() - st_saved[key].float()).abs().max().item())
                    assert diff == 0.0, f"{entry['filename']} key={key} diff={diff}"

    if entry.get("expert_chunked_3d"):
        assert saw_expert_steps, f"{entry['filename']} expected expert_steps"
    if entry.get("has_ema_grad_norm"):
        assert saw_ema_gn, f"{entry['filename']} expected ema_grad_norm"

    sub = bundle["sample_state4bit"]
    assert isinstance(sub, ZipSRState4Bit)
    assert sub.codes.dtype == torch.uint8 and sub.scale.dtype == torch.float32
    assert sub.block_size == 128

    ema_kwargs: dict[str, Any] = {
        "decay": 0.5,
        "update_every": 1,
        "async_cpu_thread": False,
        "mode": bundle["ema_mode"],
    }
    if bundle["include_rms"]:
        ema_kwargs["restore_row_rms"] = True
    if bundle["ema_mode"] == "polyak_window":
        ema_kwargs["window_size"] = 2

    ema = HostPolyakEMA(model, **ema_kwargs)
    ema.load_state_dict(bundle["ema"])
    for k, ref_t in bundle["ema"]["shadows"].items():
        diff = float((ema.get_shadow(k).float() - ref_t.float()).abs().max().item())
        assert diff == 0.0, f"{entry['filename']} ema shadow {k} diff={diff}"
    for k, ref_wb in bundle["ema"]["window_bufs"].items():
        _assert_window_bufs_equal(
            ema.state_dict()["window_bufs"].get(k),
            ref_wb,
            f"{entry['filename']} ema window_bufs[{k}]",
        )
    if bundle["ema_mode"] == "polyak_window":
        assert any(bundle["ema"]["window_bufs"].values()), "Expected non-empty window_bufs"

    # Also exercise DCP stateful load_state_dict round-trip.
    ema_dcp = HostPolyakEMA(model, **ema_kwargs)
    ema_dcp.as_dcp_stateful().load_state_dict(bundle["ema_dcp"])
    for k, ref_t in bundle["ema_dcp"]["shadows"].items():
        diff = float((ema_dcp.get_shadow(k).float() - ref_t.float()).abs().max().item())
        assert diff == 0.0, f"{entry['filename']} ema_dcp shadow {k} diff={diff}"
    ema_dcp.close()
    ema.close()

    torch.manual_seed(99)
    for _ in range(2):
        x = torch.randn(2, 16, dtype=torch.bfloat16)
        h = model.norm(model.proj(x).float())
        if with_moe:
            h = h + torch.einsum("bh,eio->bo", x.float(), model.experts.float()) * 0.01
        h.sum().backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    for p in model.parameters():
        assert torch.isfinite(p.float()).all()


@pytest.mark.parametrize("entry", _load_manifest(), ids=lambda e: e["filename"])
def test_golden_fail_closed_schema_negatives(entry: dict[str, Any], tmp_path: Path) -> None:
    bundle = _materialize_and_reload(entry, tmp_path)
    model = _TinyModel(with_moe=bundle["include_moe"])
    if entry.get("has_ema_grad_norm", False):
        from zipsr_adamw import build_zipsr_adamw

        opt = build_zipsr_adamw(
            model,
            lr=1e-3,
            mode=bundle["mode"],
            cast_2d_to_bf16=False,
            expert_chunked_3d=bundle["expert_chunked_3d"],
            max_grad_norm=1.0,
            lagged_global_clip=True,
            lagged_clip_ema_beta=0.5,
        ).optimizer
        opt.min_numel = 128
    else:
        opt = ZipSRAdamW(
            model.parameters(),
            lr=1e-3,
            mode=bundle["mode"],
            min_numel=128,
            expert_chunked_3d=bundle["expert_chunked_3d"],
        )
    base_sd = bundle["optimizer"]

    sd_bad_ver = copy.deepcopy(base_sd)
    sd_bad_ver["zipsr_meta"]["schema_version"] = 999
    with pytest.raises(ValueError, match="schema_version"):
        opt.load_state_dict(sd_bad_ver)

    sd_bad_bs = copy.deepcopy(base_sd)
    sd_bad_bs["zipsr_meta"]["block_size"] = 64
    with pytest.raises(ValueError, match="block_size"):
        opt.load_state_dict(sd_bad_bs)

    sd_bad_mode = copy.deepcopy(base_sd)
    sd_bad_mode["zipsr_meta"]["mode"] = "fp32_master"
    with pytest.raises(ValueError, match="mode"):
        opt.load_state_dict(sd_bad_mode)

    sd_bad_dtype = copy.deepcopy(base_sd)
    mq_pid = next(pid for pid, st in sd_bad_dtype["state"].items() if "m_q" in st)
    sd_bad_dtype["state"][mq_pid]["m_q"] = sd_bad_dtype["state"][mq_pid]["m_q"].to(torch.int32)
    with pytest.raises(ValueError, match="dtype"):
        opt.load_state_dict(sd_bad_dtype)
