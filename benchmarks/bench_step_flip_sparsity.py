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
"""GPT-2 124M synthetic GRPO per-step BF16 flip-sparsity & XOR compression benchmark.

Measures the hard kill criteria deciding whether in-register `bf16_int8_kahan` sparse XOR
delta sync (`EPILOGUE_DIRTY_XOR_DELTA = 4`) is empirically justified:
  - 4 arms: `fp32_adamw` (+ RTN BF16 rollout cast), `bf16_rtn`, `bf16_sr_noeco`,
    `bf16_int8_kahan` (+ `emb_state_mode="row_v_int8_m"`).
  - 3 LRs: `1e-6`, `5e-6`, `2e-5` (50 steps, fixed seed, `betas=(0.9, 0.999)`, `wd=0.01`).
  - Metrics: per-step flip ratio (overall + 2D trunk vs emb/1D, median over steps 10..40),
    cumulative flip ratio (1..40), raw `(idx, val)` wire bytes (`6 B/changed`), dense XOR
    `zstd -1` bytes, sparse delta-index + `uint16` XOR `zstd -1` bytes, and GO/KILL verdict.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import shutil
import statistics
import subprocess
import zlib
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from zipsr_adamw import build_zipsr_adamw

ARMS: tuple[str, ...] = (
    "fp32_adamw",
    "bf16_rtn",
    "bf16_sr_noeco",
    "bf16_int8_kahan",
)
LRS: tuple[float, ...] = (1e-6, 5e-6, 2e-5)
WIRE_SAMPLE_STEPS: tuple[int, ...] = (10, 20, 30, 40)


class _GPT2Block(nn.Module):
    def __init__(self, d: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.ln_1 = nn.LayerNorm(d)
        self.c_attn = nn.Linear(d, 3 * d, bias=False)
        self.c_proj = nn.Linear(d, d, bias=False)
        self.ln_2 = nn.LayerNorm(d)
        self.c_fc = nn.Linear(d, 4 * d, bias=False)
        self.c_proj_mlp = nn.Linear(4 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.ln_1(x)
        qkv = self.c_attn(h).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        a = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
        )
        x = x + self.c_proj(a.transpose(1, 2).contiguous().view(b, t, d))
        x = x + self.c_proj_mlp(F.gelu(self.c_fc(self.ln_2(x)), approximate="tanh"))
        return x


class _GPT2Model(nn.Module):
    def __init__(
        self,
        vocab_size: int = 50304,
        d: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        max_seq_len: int = 1024,
    ) -> None:
        super().__init__()
        self.wte = nn.Embedding(vocab_size, d)
        self.wpe = nn.Embedding(max_seq_len, d)
        self.h = nn.ModuleList([_GPT2Block(d, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self._init_weights(n_layers)

    def _init_weights(self, n_layers: int) -> None:
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.wpe.weight, mean=0.0, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear) and m is not self.lm_head:
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        res_std = 0.02 / math.sqrt(2.0 * n_layers)
        for blk in self.h:
            assert isinstance(blk, _GPT2Block)
            nn.init.normal_(blk.c_proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(blk.c_proj_mlp.weight, mean=0.0, std=res_std)

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        _b, t = input_ids.shape
        pos = torch.arange(0, t, device=input_ids.device, dtype=torch.long)
        x = self.wte(input_ids) + self.wpe(pos)[None, :, :]
        for blk in self.h:
            x = blk(x)
        return self.ln_f(x)


def _find_zstd() -> str | None:
    for cand in ("zstd", "/run/current-system/sw/bin/zstd"):
        found = shutil.which(cand)
        if found is not None:
            return found
        if Path(cand).is_file():
            return cand
    return None


def _compress_bytes(payload: bytes, zstd_bin: str | None) -> tuple[int, str]:
    if zstd_bin is not None:
        proc = subprocess.run(
            [zstd_bin, "-1", "-q", "-c"],
            input=payload,
            capture_output=True,
            check=True,
        )
        return len(proc.stdout), "zstd-1"
    return len(zlib.compress(payload, level=1)), "zlib-1"


def _classify_param(name: str, p: torch.Tensor) -> str:
    low = name.lower()
    if any(tok in low for tok in ("wte", "wpe", "lm_head")) or p.ndim <= 1:
        return "emb_1d"
    return "trunk_2d"


def _unique_named_params(model: nn.Module) -> list[tuple[str, nn.Parameter, str]]:
    seen: set[int] = set()
    out: list[tuple[str, nn.Parameter, str]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        out.append((name, p, _classify_param(name, p)))
    return out


def _snapshot_served_bf16_u16(
    named_params: list[tuple[str, nn.Parameter, str]],
) -> list[torch.Tensor]:
    # Export served BF16 bits (FP32 params use RTN cast, matching rollout export).
    out: list[torch.Tensor] = []
    for _name, p, _cls in named_params:
        t = p.detach()
        if t.dtype != torch.bfloat16:
            t = t.to(dtype=torch.bfloat16)
        out.append(t.contiguous().view(torch.int16).cpu().clone())
    return out


def _grpo_step_loss(
    model: _GPT2Model,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    advantages: torch.Tensor,
    ref_logp: torch.Tensor,
    kl_coef: float = 0.01,
) -> torch.Tensor:
    with torch.autocast(device_type=input_ids.device.type, dtype=torch.bfloat16):
        hid = model.forward_hidden(input_ids)
        logits = model.lm_head(hid)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        tok_logp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    # Single on-policy GRPO surrogate with low-var KL penalty to frozen reference.
    delta_lp = torch.clamp(tok_logp - ref_logp, -5.0, 5.0)
    ratio = torch.exp(delta_lp)
    clipped = torch.clamp(ratio, 0.8, 1.2)
    adv_b = advantages.unsqueeze(-1)
    pg_loss = -torch.minimum(ratio * adv_b, clipped * adv_b).mean()
    kl_diff = torch.clamp(ref_logp - tok_logp, -10.0, 10.0)
    low_var_kl = (torch.exp(kl_diff) - kl_diff - 1.0).mean()
    return pg_loss + kl_coef * low_var_kl


def _build_arm_optimizer(
    model: nn.Module,
    arm: str,
    *,
    lr: float,
    betas: tuple[float, float],
    weight_decay: float,
) -> torch.optim.Optimizer:
    if arm == "fp32_adamw":
        decay_ps, nodecay_ps = [], []
        for name, p, cls in _unique_named_params(model):
            del name
            (nodecay_ps if cls == "emb_1d" and p.ndim <= 1 else decay_ps).append(p)
        return torch.optim.AdamW(
            [
                {"params": decay_ps, "weight_decay": weight_decay},
                {"params": nodecay_ps, "weight_decay": 0.0},
            ],
            lr=lr,
            betas=betas,
            eps=1e-8,
            fused=model.wte.weight.is_cuda,  # type: ignore[attr-defined]
        )
    if arm == "bf16_rtn":
        return build_zipsr_adamw(
            model,
            lr=lr,
            betas=betas,
            eps=1e-8,
            weight_decay=weight_decay,
            mode="bf16_rtn_eco050",
            eco_ef_gain=0.0,
            use_cautious=False,
            emb_state_fp32=False,
            cast_2d_to_bf16=True,
            use_triton=True,
        ).optimizer
    if arm == "bf16_sr_noeco":
        return build_zipsr_adamw(
            model,
            lr=lr,
            betas=betas,
            eps=1e-8,
            weight_decay=weight_decay,
            mode="bf16_sr_noeco",
            use_cautious=False,
            emb_state_fp32=False,
            cast_2d_to_bf16=True,
            use_triton=True,
        ).optimizer
    if arm == "bf16_int8_kahan":
        return build_zipsr_adamw(
            model,
            lr=lr,
            betas=betas,
            eps=1e-8,
            weight_decay=weight_decay,
            mode="bf16_int8_kahan",
            use_cautious=False,
            emb_state_mode="row_v_int8_m",
            cast_2d_to_bf16=True,
            use_triton=True,
        ).optimizer
    raise ValueError(f"Unknown arm: {arm}")


def _encode_delta_payloads(
    prev_u16: list[torch.Tensor],
    curr_u16: list[torch.Tensor],
    zstd_bin: str | None,
) -> dict[str, Any]:
    dense_chunks: list[bytes] = []
    sparse_chunks: list[bytes] = []
    total_elems = 0
    total_changed = 0
    for old_t, new_t in zip(prev_u16, curr_u16, strict=True):
        xor_t = torch.bitwise_xor(old_t.reshape(-1), new_t.reshape(-1))
        total_elems += int(xor_t.numel())
        dense_chunks.append(xor_t.numpy().tobytes())
        nz = torch.nonzero(xor_t != 0, as_tuple=False).reshape(-1)
        n_nz = int(nz.numel())
        total_changed += n_nz
        if n_nz > 0:
            idx_u32 = nz.to(dtype=torch.int64)
            deltas = torch.empty_like(idx_u32)
            deltas[0] = idx_u32[0]
            if n_nz > 1:
                deltas[1:] = idx_u32[1:] - idx_u32[:-1]
            # Delta-encoded uint32 indices + uint16 XOR values.
            d_bytes = deltas.to(dtype=torch.int32).numpy().tobytes()
            v_bytes = xor_t[nz].numpy().tobytes()
            sparse_chunks.append(n_nz.to_bytes(4, "little") + d_bytes + v_bytes)
        else:
            sparse_chunks.append((0).to_bytes(4, "little"))

    full_bf16_bytes = total_elems * 2
    raw_idx_val_bytes = total_changed * 6
    dense_bytes, codec = _compress_bytes(b"".join(dense_chunks), zstd_bin)
    sparse_bytes, _ = _compress_bytes(b"".join(sparse_chunks), zstd_bin)
    return {
        "codec": codec,
        "full_bf16_bytes": full_bf16_bytes,
        "changed_elems": total_changed,
        "wire_bytes_raw_idx_val": raw_idx_val_bytes,
        "wire_bytes_dense_xor": dense_bytes,
        "wire_bytes_sparse_xor": sparse_bytes,
        "ratio_raw_idx_val": round(full_bf16_bytes / max(1, raw_idx_val_bytes), 3),
        "ratio_dense_xor": round(full_bf16_bytes / max(1, dense_bytes), 3),
        "ratio_sparse_xor": round(full_bf16_bytes / max(1, sparse_bytes), 3),
    }


def _run_one_config(
    arm: str,
    lr: float,
    *,
    device: torch.device,
    steps: int,
    bs: int,
    seq_len: int,
    seed: int,
    zstd_bin: str | None,
    batches_cpu: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    ref_logps_cpu: list[torch.Tensor],
) -> dict[str, Any]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = _GPT2Model().to(device=device, dtype=torch.float32)
    opt = _build_arm_optimizer(model, arm, lr=lr, betas=(0.9, 0.999), weight_decay=0.01)
    named_params = _unique_named_params(model)

    w0_u16 = _snapshot_served_bf16_u16(named_params)
    prev_u16 = [t.clone() for t in w0_u16]
    step_flip_all: list[float] = []
    step_flip_trunk: list[float] = []
    step_flip_emb1d: list[float] = []
    losses: list[float] = []
    wire_samples: list[dict[str, Any]] = []
    cum_flip_40 = 0.0
    nonfinite = 0

    for t in range(1, steps + 1):
        inp_c, tgt_c, adv_c = batches_cpu[t - 1]
        ref_c = ref_logps_cpu[t - 1]
        inp = inp_c.to(device=device)
        tgt = tgt_c.to(device=device)
        adv = adv_c.to(device=device)
        ref_lp = ref_c.to(device=device)

        opt.zero_grad(set_to_none=True)
        loss = _grpo_step_loss(model, inp, tgt, adv, ref_lp, kl_coef=0.01)
        lv = float(loss.detach().item())
        if not math.isfinite(lv):
            nonfinite += 1
        losses.append(round(lv, 6))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        curr_u16 = _snapshot_served_bf16_u16(named_params)
        ch_all = tot_all = ch_tr = tot_tr = ch_e1 = tot_e1 = 0
        for (_name, _p, cls), old_t, new_t in zip(named_params, prev_u16, curr_u16, strict=True):
            n_el = int(old_t.numel())
            n_ch = int((old_t != new_t).sum().item())
            tot_all += n_el
            ch_all += n_ch
            if cls == "trunk_2d":
                tot_tr += n_el
                ch_tr += n_ch
            else:
                tot_e1 += n_el
                ch_e1 += n_ch

        step_flip_all.append(ch_all / max(1, tot_all))
        step_flip_trunk.append(ch_tr / max(1, tot_tr))
        step_flip_emb1d.append(ch_e1 / max(1, tot_e1))

        if t in WIRE_SAMPLE_STEPS:
            ws = _encode_delta_payloads(prev_u16, curr_u16, zstd_bin)
            ws["step"] = t
            wire_samples.append(ws)
        if t == 40:
            cum_ch = sum(int((a != b).sum().item()) for a, b in zip(w0_u16, curr_u16, strict=True))
            cum_tot = sum(int(a.numel()) for a in w0_u16)
            cum_flip_40 = cum_ch / max(1, cum_tot)

        prev_u16 = curr_u16

    ss_slice = slice(9, min(40, steps))  # steps 10..40 inclusive
    med_all = statistics.median(step_flip_all[ss_slice])
    med_tr = statistics.median(step_flip_trunk[ss_slice])
    med_e1 = statistics.median(step_flip_emb1d[ss_slice])
    med_raw_b = statistics.median(w["wire_bytes_raw_idx_val"] for w in wire_samples)
    med_sparse_ratio = statistics.median(w["ratio_sparse_xor"] for w in wire_samples)
    med_dense_ratio = statistics.median(w["ratio_dense_xor"] for w in wire_samples)
    codec = wire_samples[0]["codec"] if wire_samples else "none"

    del model, opt, w0_u16, prev_u16
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm,
        "lr": lr,
        "steps": steps,
        "nonfinite_steps": nonfinite,
        "loss_step1": losses[0],
        "loss_step50": losses[-1],
        "median_step_flip_ratio_10_40": round(med_all, 6),
        "median_trunk_2d_flip_ratio_10_40": round(med_tr, 6),
        "median_emb_1d_flip_ratio_10_40": round(med_e1, 6),
        "cum_flip_ratio_1_40": round(cum_flip_40, 6),
        "codec": codec,
        "median_wire_bytes_raw_idx_val": int(med_raw_b),
        "median_sparse_xor_compression": round(med_sparse_ratio, 3),
        "median_dense_xor_compression": round(med_dense_ratio, 3),
        "full_bf16_bytes": wire_samples[0]["full_bf16_bytes"] if wire_samples else 0,
        "wire_samples": wire_samples,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="GPT-2 124M GRPO step-flip sparsity benchmark.")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--bs", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    zstd_bin = _find_zstd()

    # Pre-generate identical synthetic GRPO rollouts + frozen reference log-probs once.
    g = torch.Generator(device="cpu").manual_seed(args.seed + 777)
    batches_cpu: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for _ in range(args.steps):
        inp = torch.randint(0, 50304, (args.bs, args.seq_len), generator=g, dtype=torch.long)
        tgt = torch.randint(0, 50304, (args.bs, args.seq_len), generator=g, dtype=torch.long)
        raw_r = torch.randn((args.bs,), generator=g, dtype=torch.float32)
        adv = (raw_r - raw_r.mean()) / (raw_r.std(unbiased=False) + 1e-6)
        batches_cpu.append((inp, tgt, adv))

    torch.manual_seed(args.seed)
    ref_model = _GPT2Model().to(device=device, dtype=torch.bfloat16).eval()
    ref_logps_cpu: list[torch.Tensor] = []
    with torch.no_grad():
        for inp_c, tgt_c, _adv_c in batches_cpu:
            inp = inp_c.to(device=device)
            tgt = tgt_c.to(device=device)
            hid = ref_model.forward_hidden(inp)
            lp = F.log_softmax(ref_model.lm_head(hid).float(), dim=-1)
            tok_lp = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu()
            ref_logps_cpu.append(tok_lp)
    del ref_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    results: dict[str, dict[str, Any]] = {}
    for lr in LRS:
        lr_key = f"{lr:.0e}"
        results[lr_key] = {}
        for arm in ARMS:
            row = _run_one_config(
                arm,
                lr,
                device=device,
                steps=args.steps,
                bs=args.bs,
                seq_len=args.seq_len,
                seed=args.seed,
                zstd_bin=zstd_bin,
                batches_cpu=batches_cpu,
                ref_logps_cpu=ref_logps_cpu,
            )
            results[lr_key][arm] = row
            print(
                f"[lr={lr_key}] {arm:<16} flip={row['median_step_flip_ratio_10_40'] * 100:6.3f}% "
                f"(2d={row['median_trunk_2d_flip_ratio_10_40'] * 100:6.3f}% e1={row['median_emb_1d_flip_ratio_10_40'] * 100:6.3f}%) "
                f"cum40={row['cum_flip_ratio_1_40'] * 100:6.2f}% "
                f"sparse_x={row['median_sparse_xor_compression']:6.2f}x dense_x={row['median_dense_xor_compression']:6.2f}x "
                f"({row['codec']})",
                flush=True,
            )

    # Evaluate hard GO / KILL verdict at RL LRs (1e-6 and 5e-6).
    verdicts: dict[str, Any] = {}
    for lr_key in ("1e-06", "5e-06"):
        k_row = results[lr_key]["bf16_int8_kahan"]
        s_row = results[lr_key]["bf16_sr_noeco"]
        flip_k = float(k_row["median_step_flip_ratio_10_40"])
        flip_s = float(s_row["median_step_flip_ratio_10_40"])
        sr_over_k = flip_s / max(flip_k, 1e-12)
        comp_k = float(k_row["median_sparse_xor_compression"])
        c1 = flip_k <= 0.05
        c2 = sr_over_k >= 3.0
        c3 = comp_k >= 10.0
        verdicts[lr_key] = {
            "kahan_flip_ratio": flip_k,
            "sr_flip_ratio": flip_s,
            "sr_over_kahan_ratio": round(sr_over_k, 3),
            "kahan_sparse_xor_compression": comp_k,
            "pass_flip_le_5pct": c1,
            "pass_sr_ge_3x_kahan": c2,
            "pass_sparse_xor_ge_10x": c3,
            "verdict": "GO" if (c1 and c2 and c3) else "KILL",
        }
    overall_verdict = "GO" if all(v["verdict"] == "GO" for v in verdicts.values()) else "KILL"

    payload: dict[str, Any] = {
        "schema": "zipsr_step_flip_sparsity_v1",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "model": "gpt2_124m_tied",
        "steps": args.steps,
        "bs": args.bs,
        "seq_len": args.seq_len,
        "seed": args.seed,
        "zstd_bin": zstd_bin or "zlib_fallback",
        "results": results,
        "kill_criteria_verdicts": verdicts,
        "overall_verdict": overall_verdict,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"OVERALL_VERDICT={overall_verdict} -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
