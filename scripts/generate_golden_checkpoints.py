#!/usr/bin/env python3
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
"""Zero-binary JSON golden checkpoint generator and integrity verifier.

Exports deterministic Schema v2 snapshots from immutable historical wheels in
isolated `python -I -B` subprocesses without committing binary artifacts to git
(preserving OpenSSF Scorecard `Binary-Artifacts = 10/10`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
MAX_JSON_BYTES = 262_144
BANNED_BINARY_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".whl", ".so", ".pkl")

_SUBPROCESS_PRODUCER = r"""
import json
import os
import sys

whl_dir = sys.argv[1]
mode = sys.argv[2]
include_moe = sys.argv[3] == "1"
include_rms = sys.argv[4] == "1"
include_full = sys.argv[5] == "1"
out_path = sys.argv[6]

sys.path[:0] = [whl_dir]

import torch
import torch.nn as nn
import zipsr_adamw
from zipsr_adamw import HostPolyakEMA, ZipSRAdamW, build_zipsr_adamw
from zipsr_adamw.distributed.state_subclass import ZipSRState4Bit


def encode_obj(obj):
    if isinstance(obj, ZipSRState4Bit):
        return {
            "__zipsr_state4bit__": True,
            "kind": str(obj.kind),
            "shape": [int(d) for d in obj._shape],
            "block_size": int(obj.block_size),
            "codes": encode_obj(obj.codes),
            "scale": encode_obj(obj.scale),
        }
    if isinstance(obj, torch.Tensor):
        t = obj.detach().cpu().contiguous()
        raw = bytes(t.reshape(-1).view(torch.uint8).tolist()).hex()
        return {
            "__zipsr_tensor__": True,
            "dtype": str(t.dtype).replace("torch.", ""),
            "shape": [int(d) for d in t.shape],
            "raw_u8_hex": raw,
        }
    if isinstance(obj, dict):
        return {
            "__zipsr_dict__": True,
            "items": [[encode_obj(k), encode_obj(v)] for k, v in obj.items()],
        }
    if isinstance(obj, tuple):
        return {"__zipsr_tuple__": True, "items": [encode_obj(x) for x in obj]}
    if isinstance(obj, list):
        return [encode_obj(x) for x in obj]
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return obj
    raise TypeError(f"Unsupported golden fixture value type: {type(obj).__name__}")


class TinyModel(nn.Module):
    def __init__(self, with_moe: bool) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=False).to(torch.bfloat16)
        self.norm = nn.LayerNorm(16).to(torch.float32)
        if with_moe:
            self.experts = nn.Parameter(torch.randn(2, 16, 16, dtype=torch.bfloat16))


torch.manual_seed(0)
model = TinyModel(include_moe)
expert_chunked_3d = bool(include_moe and include_full)
ema_mode = "polyak_window" if include_full else "ema"

if include_full:
    bundle = build_zipsr_adamw(
        model,
        lr=1e-3,
        mode=mode,
        cast_2d_to_bf16=False,
        expert_chunked_3d=expert_chunked_3d,
        max_grad_norm=1.0,
        lagged_global_clip=True,
        lagged_clip_ema_beta=0.5,
    )
    opt = bundle.optimizer
    opt.min_numel = 128
    ctl = bundle.controller
else:
    opt = ZipSRAdamW(model.parameters(), lr=1e-3, mode=mode, min_numel=128)
    ctl = None

ema_kwargs = {"decay": 0.5, "update_every": 1, "async_cpu_thread": False, "mode": ema_mode}
if include_rms:
    ema_kwargs["restore_row_rms"] = True
if include_full:
    ema_kwargs["window_size"] = 2
ema = HostPolyakEMA(model, **ema_kwargs)

for step in (1, 2):
    x = torch.randn(2, 16, dtype=torch.bfloat16)
    h = model.norm(model.proj(x).float())
    if include_moe:
        h = h + torch.einsum("bh,eio->bo", x.float(), model.experts.float()) * 0.01
    h.sum().backward()
    if ctl is not None:
        from zipsr_adamw import ZeroSyncInBackwardClipper

        ctl.step()
        clipper = ZeroSyncInBackwardClipper(clip_mode="ema_norm", ema_beta=0.5)
        if model.proj.weight in opt.state:
            clipper.clip(
                model.proj.weight,
                torch.ones_like(model.proj.weight),
                opt_state=opt.state[model.proj.weight],
                world_size=1,
            )
    else:
        opt.step()
    opt.zero_grad(set_to_none=True)
    ema.update(step=step)

opt_sd = opt.state_dict()
ema_sd = ema.state_dict()
ema_dcp_sd = ema.as_dcp_stateful().state_dict()
ema.close()

sample_state4bit = ZipSRState4Bit.from_float(model.proj.weight.detach().float(), kind="nf4", block_size=128)
payload = {
    "format": "zipsr_golden_json_v1",
    "producer_version": str(zipsr_adamw.__version__),
    "mode": mode,
    "include_moe": include_moe,
    "include_rms": include_rms,
    "expert_chunked_3d": expert_chunked_3d,
    "ema_mode": ema_mode,
    "has_ema_grad_norm": bool(include_full),
    "schema_version": int(opt_sd["zipsr_meta"]["schema_version"]),
    "model": encode_obj(model.state_dict()),
    "optimizer": encode_obj(opt_sd),
    "ema": encode_obj(ema_sd),
    "ema_dcp": encode_obj(ema_dcp_sd),
    "sample_state4bit": encode_obj(sample_state4bit),
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, sort_keys=True)
    fh.write("\n")
print("GOLDEN_OK", zipsr_adamw.__version__, mode, os.path.getsize(out_path))
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_fixtures(fixtures_dir: Path) -> int:
    manifest_path = fixtures_dir / "MANIFEST.json"
    if not manifest_path.is_file():
        print(f"ERROR: missing manifest: {manifest_path}", file=sys.stderr)
        return 1
    bad_bins = sorted(
        p
        for p in fixtures_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in BANNED_BINARY_SUFFIXES
        and "kernel_parity" not in p.relative_to(fixtures_dir).parts
    )
    if bad_bins:
        print(
            f"ERROR: binary artifacts forbidden under {fixtures_dir}: {bad_bins}", file=sys.stderr
        )
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("fixtures", [])
    if not entries:
        print("ERROR: MANIFEST.json has no fixtures", file=sys.stderr)
        return 1
    for entry in entries:
        fp = fixtures_dir / entry["filename"]
        if not fp.is_file():
            print(f"ERROR: missing fixture {fp}", file=sys.stderr)
            return 1
        size = fp.stat().st_size
        if size != int(entry["file_bytes"]):
            print(
                f"ERROR: size mismatch for {fp}: {size} != {entry['file_bytes']}", file=sys.stderr
            )
            return 1
        if size > MAX_JSON_BYTES:
            print(
                f"ERROR: fixture exceeds max JSON budget ({MAX_JSON_BYTES} B): {fp} ({size} B)",
                file=sys.stderr,
            )
            return 1
        digest = _sha256_file(fp)
        if digest != entry["file_sha256"]:
            print(
                f"ERROR: sha256 mismatch for {fp}: {digest} != {entry['file_sha256']}",
                file=sys.stderr,
            )
            return 1
        payload = json.loads(fp.read_text(encoding="utf-8"))
        assert payload["format"] == "zipsr_golden_json_v1", fp
        assert payload["producer_version"] == entry["producer_version"], fp
        assert int(payload["schema_version"]) == int(entry["schema_version"]), fp
    print(f"OK: {len(entries)} golden JSON fixture(s) verified (zero binary artifacts).")
    return 0


def _generate_one(
    *,
    python_exe: str,
    wheel_path: Path,
    out_path: Path,
    mode: str,
    include_moe: bool,
    include_rms: bool,
    include_full: bool = False,
) -> dict[str, Any]:
    wheel_sha256 = _sha256_file(wheel_path)
    with tempfile.TemporaryDirectory(prefix="zipsr_golden_") as td:
        with zipfile.ZipFile(wheel_path) as zf:
            zf.extractall(td)
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["HIP_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONHASHSEED"] = "0"
        proc = subprocess.run(
            [
                python_exe,
                "-I",
                "-B",
                "-c",
                _SUBPROCESS_PRODUCER,
                td,
                mode,
                "1" if include_moe else "0",
                "1" if include_rms else "0",
                "1" if include_full else "0",
                str(out_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed generating {out_path.name} from {wheel_path.name}:\n"
                f"stdout={proc.stdout}\nstderr={proc.stderr}"
            )
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    size = out_path.stat().st_size
    if size > MAX_JSON_BYTES:
        raise RuntimeError(
            f"Generated fixture too large: {out_path} ({size} B > {MAX_JSON_BYTES} B)"
        )
    return {
        "filename": out_path.name,
        "producer_version": payload["producer_version"],
        "mode": mode,
        "include_moe": include_moe,
        "include_rms": include_rms,
        "expert_chunked_3d": bool(payload.get("expert_chunked_3d", False)),
        "ema_mode": str(payload.get("ema_mode", "ema")),
        "has_ema_grad_norm": bool(payload.get("has_ema_grad_norm", False)),
        "wheel_name": wheel_path.name,
        "wheel_sha16": wheel_sha256[:16],
        "file_bytes": size,
        "file_sha256": _sha256_file(out_path),
        "schema_version": int(payload["schema_version"]),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify zero-binary JSON golden checkpoints."
    )
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_FIXTURES_DIR)
    parser.add_argument(
        "--verify-only", action="store_true", help="Verify MANIFEST.json and zero binary artifacts."
    )
    parser.add_argument(
        "--append-v021-full",
        action="store_true",
        help="Leave existing golden JSONs untouched and append golden_v021_full.json.",
    )
    parser.add_argument(
        "--python", default=sys.executable, help="Python interpreter with torch installed."
    )
    parser.add_argument("--v013-wheel", type=Path, default=None)
    parser.add_argument("--v020-wheel", type=Path, default=None)
    parser.add_argument("--v021-wheel", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.verify_only:
        return _verify_fixtures(args.fixtures_dir)

    if args.append_v021_full:
        if args.v021_wheel is None or not args.v021_wheel.is_file():
            print("ERROR: provide --v021-wheel for --append-v021-full", file=sys.stderr)
            return 2
        manifest_path = args.fixtures_dir / "MANIFEST.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        new_entry = _generate_one(
            python_exe=args.python,
            wheel_path=args.v021_wheel,
            out_path=args.fixtures_dir / "golden_v021_full.json",
            mode="bf16_int8_kahan",
            include_moe=True,
            include_rms=True,
            include_full=True,
        )
        entries = [e for e in manifest["fixtures"] if e["filename"] != "golden_v021_full.json"]
        entries.append(new_entry)
        manifest["fixtures"] = entries
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return _verify_fixtures(args.fixtures_dir)

    specs = [
        ("golden_v013.json", args.v013_wheel, "bf16_sr_noeco", False, False, False),
        ("golden_v020.json", args.v020_wheel, "bf16_int8_kahan", False, False, False),
        ("golden_v021.json", args.v021_wheel, "bf16_int8_kahan", True, True, False),
        ("golden_v021_full.json", args.v021_wheel, "bf16_int8_kahan", True, True, True),
    ]
    missing = [name for name, wp, _, _, _, _ in specs if wp is None or not wp.is_file()]
    if missing:
        print(f"ERROR: provide valid wheel paths for: {missing}", file=sys.stderr)
        return 2

    args.fixtures_dir.mkdir(parents=True, exist_ok=True)
    entries = [
        _generate_one(
            python_exe=args.python,
            wheel_path=wp,  # type: ignore[arg-type]
            out_path=args.fixtures_dir / fname,
            mode=mode,
            include_moe=inc_moe,
            include_rms=inc_rms,
            include_full=inc_full,
        )
        for fname, wp, mode, inc_moe, inc_rms, inc_full in specs
    ]
    manifest = {
        "manifest_version": 1,
        "format": "zipsr_golden_json_v1",
        "binary_artifacts_committed": False,
        "fixtures": entries,
    }
    manifest_path = args.fixtures_dir / "MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return _verify_fixtures(args.fixtures_dir)


if __name__ == "__main__":
    raise SystemExit(main())
