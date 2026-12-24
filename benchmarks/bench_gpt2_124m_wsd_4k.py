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
"""Public Standalone CUDA Benchmark: GPT-2 124M 4,000-Step WSD (1-sqrt -> 0.0) Tail-PPL Parity.

Compares FP32 AdamW(fused=True) against ZipSR-AdamW (bf16_sr_noeco, HostPolyakEMA polyak_window
and edm2_power, and bf16_int8_kahan tail hot-swap + HostPolyakEMA) using shared-trunk forking
at step 3400 for zero seed confounding.

Public data sources downloaded directly at runtime:
  - kjj0/fineweb10B-gpt2 (train shards 000001..000021, val shard 000000)
  - EleutherAI/lambada_openai (en, test, 5,153 examples, exact FP32 MATH SDPA)
  - Salesforce/wikitext (wikitext-103-raw-v1, validation, exact FP32 MATH SDPA)

Optional dependencies required to run:
  - numpy, tiktoken, datasets

Usage:
  PYTHONPATH=src python benchmarks/bench_gpt2_124m_wsd_4k.py --preflight \
      --work-dir ./zipsr_wsd_out --ckpt-dir ./zipsr_wsd_ckpts --data-dir ./fineweb10b_gpt2
  PYTHONPATH=src python benchmarks/bench_gpt2_124m_wsd_4k.py --run-all \
      --work-dir ./zipsr_wsd_out --ckpt-dir ./zipsr_wsd_ckpts --data-dir ./fineweb10b_gpt2 \
      --device cuda:0 --seed 42
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
import platform
import shutil
import statistics
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

import zipsr_adamw as za

DEFAULT_WORK_DIR = Path("./zipsr_wsd_out")
DEFAULT_CKPT_DIR = Path("./zipsr_wsd_ckpts")
DEFAULT_DATA_DIR = Path("./fineweb10b_gpt2")
_FINEWEB_URL_PREFIX = "https://huggingface.co/datasets/kjj0/fineweb10B-gpt2/"


def _val_shard(data_dir: Path) -> Path:
    return data_dir / "val" / "fineweb_val_000000.bin"


def _train_shards(data_dir: Path) -> list[Path]:
    return [data_dir / "train" / f"fineweb_train_{i:06d}.bin" for i in range(1, 22)]


EXPECTED_MAGIC = 20240520
EXPECTED_TRAIN_BYTES = 200_001_024
GLOBAL_BATCH_TOKENS = 524_288
SEQ_LEN = 1024
VOCAB_SIZE = 50257
N_LAYER = 12
N_HEAD = 12
N_EMBD = 768

SEED = 42
MAX_STEPS = 4000
WARMUP_STEPS = 200
STABLE_END_STEP = 3400
DECAY_STEPS = 600
MAX_LR = 6.0e-4
BETAS = (0.9, 0.95)
EPS = 1.0e-8
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
LR_SCHEDULE_DESC = "wsd_1_minus_sqrt_to_0p0: warmup 1..200 linear 0->6e-4, stable 201..3400 at 6e-4, decay 3401..4000 lr=max_lr*(1-sqrt((step-3400)/600))"

ANNEAL_EVAL_STEPS = (3400, 3500, 3600, 3700, 3800, 3900, 4000)
FULL_VAL_BATCHES = 640  # 640 * 16 * 1024 = 10,485,760 tokens
FAST_VAL_BATCHES = 128  # 128 * 16 * 1024 = 2,097,152 tokens
VAL_BATCH_SIZE = 16
EMB_NAMES = frozenset({"wte.weight", "wpe.weight", "lm_head.weight"})


def _now_utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, sort_keys=True) + "\n")


def wsd_1_sqrt_lr(step_1based: int) -> float:
    """Exact WSD 1-sqrt -> 0.0 schedule for 1-based step in 1..4000."""
    s = int(step_1based)
    if s <= WARMUP_STEPS:
        return MAX_LR * (float(s) / float(WARMUP_STEPS))
    if s <= STABLE_END_STEP:
        return MAX_LR
    prog = min(1.0, max(0.0, float(s - STABLE_END_STEP) / float(DECAY_STEPS)))
    return MAX_LR * max(0.0, 1.0 - math.sqrt(prog))


def _set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = float(lr)


def download_shard(
    name: str, dest: Path, expected_bytes: int | None = None
) -> tuple[str, str, float]:
    if dest.is_file() and (expected_bytes is None or dest.stat().st_size == expected_bytes):
        with dest.open("rb") as fh:
            if struct.unpack("<i", fh.read(4))[0] == EXPECTED_MAGIC:
                return (name, "cached", 0.0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"{_FINEWEB_URL_PREFIX}resolve/main/{name}"
    if not url.startswith(_FINEWEB_URL_PREFIX):
        raise ValueError(f"Unexpected shard URL: {url}")
    for attempt in range(1, 6):
        tmp = dest.parent / f".{name}.tmp.{os.getpid()}.{attempt}"
        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib/3"})
            with urllib.request.urlopen(req, timeout=240) as resp, tmp.open("wb") as out_f:
                while True:
                    chunk = resp.read(4 << 20)
                    if not chunk:
                        break
                    out_f.write(chunk)
            sz = tmp.stat().st_size
            if expected_bytes is not None and sz != expected_bytes:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"{name}: size {sz} != {expected_bytes}")
            with tmp.open("rb") as fh:
                magic = struct.unpack("<i", fh.read(4))[0]
            if magic != EXPECTED_MAGIC:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"{name}: magic {magic} != {EXPECTED_MAGIC}")
            os.replace(tmp, dest)
            return (name, f"ok(a{attempt})", round(time.perf_counter() - t0, 1))
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            print(f"[DL RETRY] {name} a{attempt}: {type(exc).__name__}: {exc}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"Failed downloading {name}")


def ensure_fineweb_shards(data_dir: Path, n_train: int = 21) -> None:
    t0 = time.perf_counter()
    val_shard = _val_shard(data_dir)
    train_shards = _train_shards(data_dir)
    jobs: list[tuple[str, Path, int | None]] = [("fineweb_val_000000.bin", val_shard, None)]
    for i in range(1, n_train + 1):
        jobs.append((f"fineweb_train_{i:06d}.bin", train_shards[i - 1], EXPECTED_TRAIN_BYTES))
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(download_shard, nm, dst, exp) for nm, dst, exp in jobs]
        done_n = 0
        for fut in as_completed(futs):
            res = fut.result()
            done_n += 1
            if done_n % 4 == 0 or done_n == len(jobs):
                print(f"[DL] {done_n}/{len(jobs)} last={res}", flush=True)
    print(
        f"[DL DONE] {len(jobs)} FineWeb shards verified in {time.perf_counter() - t0:.1f}s",
        flush=True,
    )


class BinShardReader:
    """Deterministic uint16 FineWeb-10B shard reader with serializable cursor."""

    def __init__(self, shards: list[Path], batch_size: int, seq_len: int) -> None:
        self.shards = list(shards)
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.shard_idx = 0
        self.token_offset = 0
        self.epoch = 0
        self._cache: dict[int, np.ndarray] = {}

    def _get_tokens(self, idx: int) -> np.ndarray:
        if idx not in self._cache:
            if len(self._cache) >= 2:
                self._cache.pop(next(iter(self._cache)))
            hdr = np.fromfile(self.shards[idx], dtype=np.int32, count=256)
            assert int(hdr[0]) == EXPECTED_MAGIC, f"Bad magic in {self.shards[idx]}"
            n_tok = int(hdr[2])
            toks = np.fromfile(self.shards[idx], dtype=np.uint16, offset=1024, count=n_tok)
            self._cache[idx] = toks
        return self._cache[idx]

    def reset(self) -> None:
        self.shard_idx = 0
        self.token_offset = 0
        self.epoch = 0

    def state_dict(self) -> dict[str, int]:
        return {
            "shard_idx": int(self.shard_idx),
            "token_offset": int(self.token_offset),
            "epoch": int(self.epoch),
        }

    def load_state_dict(self, st: dict[str, int]) -> None:
        self.shard_idx = int(st["shard_idx"])
        self.token_offset = int(st["token_offset"])
        self.epoch = int(st["epoch"])

    def next_microbatch(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        need = self.batch_size * self.seq_len + 1
        buf = np.empty(need, dtype=np.int64)
        filled = 0
        while filled < need:
            toks = self._get_tokens(self.shard_idx)
            avail = len(toks) - self.token_offset
            take = min(need - filled, avail)
            buf[filled : filled + take] = toks[self.token_offset : self.token_offset + take]
            filled += take
            self.token_offset += take
            if self.token_offset >= len(toks):
                self.token_offset = 0
                self.shard_idx += 1
                if self.shard_idx >= len(self.shards):
                    self.shard_idx = 0
                    self.epoch += 1
        x = torch.from_numpy(buf[:-1].reshape(self.batch_size, self.seq_len).copy()).to(
            device, non_blocking=True
        )
        y = torch.from_numpy(buf[1:].reshape(self.batch_size, self.seq_len).copy()).to(
            device, non_blocking=True
        )
        return x, y


def _chunked_ce(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, chunk_tokens: int = 4096
) -> torch.Tensor:
    b, t, h = hidden.shape
    hf = hidden.reshape(b * t, h)
    tf = targets.reshape(b * t)
    n_tok = b * t
    if n_tok <= chunk_tokens:
        logits = F.linear(hf, weight.to(dtype=hf.dtype))
        return F.cross_entropy(logits.float(), tf)

    def _seg_sum(h_sl: torch.Tensor, w_ref: torch.Tensor, t_sl: torch.Tensor) -> torch.Tensor:
        lg = F.linear(h_sl, w_ref.to(dtype=h_sl.dtype))
        return F.cross_entropy(lg.float(), t_sl, reduction="sum")

    total = hf.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        h_sl = hf[start:end]
        t_sl = tf[start:end]
        if torch.is_grad_enabled() and (h_sl.requires_grad or weight.requires_grad):
            total = total + grad_checkpoint(_seg_sum, h_sl, weight, t_sl, use_reentrant=False)
        else:
            total = total + _seg_sum(h_sl, weight, t_sl)
    return total / float(n_tok)


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int, *, use_math_sdpa: bool = False) -> None:
        super().__init__()
        self.n_head = int(n_head)
        self.head_dim = int(n_embd) // int(n_head)
        self.use_math_sdpa = bool(use_math_sdpa)
        self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=True)
        self.c_proj = nn.Linear(n_embd, n_embd, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(c, dim=2)
        q = q.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        if self.use_math_sdpa:
            scale = 1.0 / math.sqrt(float(self.head_dim))
            att = torch.matmul(q, k.transpose(-2, -1)) * scale
            mask = torch.triu(
                torch.full((t, t), float("-inf"), device=x.device, dtype=att.dtype), diagonal=1
            )
            att = F.softmax(att + mask, dim=-1)
            y = torch.matmul(att, v)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.c_proj(y.transpose(1, 2).contiguous().view(b, t, c))


class MLP(nn.Module):
    def __init__(self, n_embd: int) -> None:
        super().__init__()
        self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=True)
        self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.c_proj(F.gelu(self.c_fc(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int, *, use_math_sdpa: bool = False) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, use_math_sdpa=use_math_sdpa)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT2Small124M(nn.Module):
    """Standard GPT-2 124M (vocab_size=50257, 12L/12H/768D, tied wte/lm_head, no dropout)."""

    def __init__(
        self,
        *,
        vocab_size: int = VOCAB_SIZE,
        n_layer: int = N_LAYER,
        n_head: int = N_HEAD,
        n_embd: int = N_EMBD,
        seq_len: int = SEQ_LEN,
        chunked_ce_tokens: int = 4096,
        use_math_sdpa: bool = False,
        init_seed: int = SEED,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.n_layer = int(n_layer)
        self.n_head = int(n_head)
        self.n_embd = int(n_embd)
        self.seq_len = int(seq_len)
        self.chunked_ce_tokens = int(chunked_ce_tokens)
        self.use_math_sdpa = bool(use_math_sdpa)
        self.use_grad_ckpt = False
        self.mixed_emb32 = False
        self.pad_vocab_to_64 = (self.vocab_size % 64) != 0
        self._vocab_pad = (64 - (self.vocab_size % 64)) % 64

        self.wte = nn.Embedding(self.vocab_size, self.n_embd)
        self.wpe = nn.Embedding(self.seq_len, self.n_embd)
        self.blocks = nn.ModuleList(
            [
                Block(self.n_embd, self.n_head, use_math_sdpa=self.use_math_sdpa)
                for _ in range(self.n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(self.n_embd)
        self.lm_head = nn.Linear(self.n_embd, self.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self._compiled_blocks: list[Any] | None = None
        self._deterministic_init(init_seed)

    def enable_per_block_compile(self) -> None:
        self._compiled_blocks = [torch.compile(blk) for blk in self.blocks]

    def _deterministic_init(self, init_seed: int) -> None:
        gen = torch.Generator(device="cpu").manual_seed(int(init_seed))
        proj_std = 0.02 / math.sqrt(2.0 * float(self.n_layer))
        with torch.no_grad():
            for name, p in self.named_parameters():
                if name.endswith(".weight") and ("ln_" in name):
                    p.fill_(1.0)
                elif name.endswith(".bias"):
                    p.zero_()
                elif name.endswith("c_proj.weight"):
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * proj_std)
                else:
                    p.copy_(torch.randn(p.shape, generator=gen, dtype=torch.float32) * 0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        _, t = idx.shape
        pos = torch.arange(0, t, device=idx.device, dtype=torch.long)
        x = self.wte(idx) + self.wpe(pos).unsqueeze(0)
        if self.mixed_emb32 and x.dtype != torch.bfloat16:
            x = x.to(dtype=torch.bfloat16)
        blks = (
            self._compiled_blocks
            if (self._compiled_blocks is not None and self.training)
            else self.blocks
        )
        for blk in blks:
            if self.use_grad_ckpt and self.training:
                x = grad_checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        if self.mixed_emb32:
            lnf_dt = self.ln_f.weight.dtype
            x = self.ln_f(x if x.dtype == lnf_dt else x.to(dtype=lnf_dt))
            if x.dtype != torch.bfloat16:
                x = x.to(dtype=torch.bfloat16)
        else:
            x = self.ln_f(x)
        if (
            self.chunked_ce_tokens > 0
            and targets is not None
            and (self.training or self.mixed_emb32)
        ):
            return None, _chunked_ce(
                x, self.lm_head.weight, targets, chunk_tokens=self.chunked_ce_tokens
            )
        w_out = self.lm_head.weight
        if self.training and self.pad_vocab_to_64 and self._vocab_pad > 0:
            # Tensor-Core 64-aligned GEMM with exact zero-pad slice back to vocab_size=50257 (zero math change)
            w_eff = F.pad(w_out.to(dtype=x.dtype), (0, 0, 0, self._vocab_pad))
            logits = F.linear(x, w_eff)[..., : self.vocab_size]
        else:
            logits = (
                F.linear(x, w_out.to(dtype=x.dtype)) if x.dtype != w_out.dtype else self.lm_head(x)
            )
        loss = (
            F.cross_entropy(logits.float().view(-1, self.vocab_size), targets.view(-1))
            if targets is not None
            else None
        )
        return (None if self.training else logits), loss


def _extract_model_sd_fp32(model: nn.Module) -> dict[str, torch.Tensor]:
    sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    sd["lm_head.weight"] = sd["wte.weight"]
    return sd


def _round_2d_trunk_to_bf16_sd(sd_fp32: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return FP32-container state dict whose 2D trunk weights are BF16-rounded while emb/norms stay FP32."""
    out: dict[str, torch.Tensor] = {}
    for k, v in sd_fp32.items():
        if k in EMB_NAMES or "ln_" in k or v.ndim < 2:
            out[k] = v.detach().cpu().float().clone()
        else:
            out[k] = v.detach().cpu().to(torch.bfloat16).to(torch.float32).clone()
    out["lm_head.weight"] = out["wte.weight"]
    return out


def _ema_export_fp32_sd(ema: za.HostPolyakEMA) -> dict[str, torch.Tensor]:
    ema.wait()
    raw = ema.export_state_dict()
    sd = {k: v.detach().cpu().float().clone() for k, v in raw.items()}
    if "wte.weight" in sd:
        sd["lm_head.weight"] = sd["wte.weight"]
    return sd


def load_lambada_openai_items() -> list[dict[str, Any]]:
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("EleutherAI/lambada_openai", "en", split="test")
    items: list[dict[str, Any]] = []
    for row in ds:
        ctx_s, tgt_w = str(row["text"]).rsplit(" ", 1)
        ct = enc.encode(ctx_s, allowed_special="all")
        tt = enc.encode(" " + tgt_w, allowed_special="all")
        items.append({"ctx_toks": ct, "tgt_toks": tt, "max_len": min(SEQ_LEN, len(ct) + len(tt))})
    assert len(items) == 5153, f"Unexpected LAMBADA count: {len(items)}"
    return items


def load_wikitext103_val_tokens() -> np.ndarray:
    import tiktoken
    from datasets import load_dataset

    enc = tiktoken.get_encoding("gpt2")
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    full_text = "\n\n".join(str(r["text"]) for r in ds if str(r["text"]).strip())
    toks = enc.encode(full_text, allowed_special="all")
    return np.asarray(toks, dtype=np.int64)


@torch.no_grad()
def eval_state_dict(
    sd_fp32: dict[str, torch.Tensor],
    *,
    val_reader: BinShardReader,
    val_batches: int,
    lambada_items: list[dict[str, Any]],
    wt103_tokens: np.ndarray | None,
    device: torch.device,
    lambada_bs: int = 32,
) -> dict[str, Any]:
    """Evaluate a state dict under exact FP32 MATH SDPA (FineWeb val + LAMBADA + optional WikiText-103)."""
    t0 = time.perf_counter()
    ev_model = GPT2Small124M(chunked_ce_tokens=0, use_math_sdpa=True)
    ev_model.mixed_emb32 = False
    ev_model.load_state_dict({k: v.float() for k, v in sd_fp32.items()}, strict=True)
    assert ev_model.lm_head.weight.data_ptr() == ev_model.wte.weight.data_ptr()
    ev_model.eval().to(device)

    # 1. FineWeb-10B val loss (BF16 autocast matching training precision)
    val_reader.reset()
    fw_sum = 0.0
    for _ in range(val_batches):
        vx, vy = val_reader.next_microbatch(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, vloss = ev_model(vx, vy)
        assert vloss is not None
        fw_sum += float(vloss.item())
    fineweb_val_loss = fw_sum / float(val_batches)

    # 2. LAMBADA OpenAI (5,153 examples) & WikiText-103 under exact FP32 MATH SDPA (TF32 strictly OFF)
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        order = sorted(range(len(lambada_items)), key=lambda i: lambada_items[i]["max_len"])
        total = len(lambada_items)
        total_nll = 0.0
        exact_hits = 0
        nonfinite = 0
        max_pdiff = 0.0
        for b_start in range(0, total, lambada_bs):
            idxs = order[b_start : b_start + lambada_bs]
            seqs, ctx_lens, tgt_lens = [], [], []
            for ii in idxs:
                ct = lambada_items[ii]["ctx_toks"]
                tt = lambada_items[ii]["tgt_toks"]
                seq = ct + tt
                if len(seq) > SEQ_LEN:
                    keep_ctx = max(1, SEQ_LEN - len(tt))
                    ct = ct[-keep_ctx:]
                    seq = ct + tt
                seqs.append(seq)
                ctx_lens.append(len(ct))
                tgt_lens.append(len(tt))
            mlen = max(len(s) for s in seqs)
            tok_t = torch.zeros((len(seqs), mlen), dtype=torch.long, device=device)
            for i, s in enumerate(seqs):
                tok_t[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            logits, _ = ev_model(tok_t, targets=None)
            assert logits is not None
            if not torch.isfinite(logits).all():
                nonfinite += 1
            shift_l = logits[:, :-1, :].float()
            shift_t = tok_t[:, 1:]
            flat_loss = F.cross_entropy(
                shift_l.reshape(-1, shift_l.size(-1)), shift_t.reshape(-1), reduction="none"
            ).view(len(seqs), mlen - 1)
            preds = shift_l.argmax(dim=-1)
            for i in range(len(seqs)):
                s_idx = ctx_lens[i] - 1
                e_idx = s_idx + tgt_lens[i]
                ex_nll = float(flat_loss[i, s_idx:e_idx].sum().item())
                hit = bool((preds[i, s_idx:e_idx] == shift_t[i, s_idx:e_idx]).all().item())
                total_nll += ex_nll
                exact_hits += int(hit)
                if b_start == 0 and i < 4:
                    ut = torch.tensor(seqs[i], dtype=torch.long, device=device).unsqueeze(0)
                    ul, _ = ev_model(ut, targets=None)
                    assert ul is not None
                    usl = ul[0, :-1, :].float()
                    ust = ut[0, 1:]
                    u_nll = float(
                        F.cross_entropy(usl[s_idx:e_idx], ust[s_idx:e_idx], reduction="sum").item()
                    )
                    max_pdiff = max(max_pdiff, abs(ex_nll - u_nll))

        mean_nll = total_nll / float(total)
        lambada_ppl = math.exp(min(mean_nll, 100.0))

        # 3. Optional WikiText-103 val PPL (exact FP32 MATH SDPA, non-overlapping 1024-token chunks)
        wt103_ppl: float | None = None
        wt103_tokens_eval = 0
        if wt103_tokens is not None:
            n_chunks = (len(wt103_tokens) - 1) // SEQ_LEN
            wt_nll = 0.0
            wt_toks = 0
            for c_start in range(0, n_chunks, 8):
                c_end = min(n_chunks, c_start + 8)
                xs, ys = [], []
                for ci in range(c_start, c_end):
                    off = ci * SEQ_LEN
                    xs.append(wt103_tokens[off : off + SEQ_LEN])
                    ys.append(wt103_tokens[off + 1 : off + SEQ_LEN + 1])
                xt = torch.from_numpy(np.stack(xs)).to(device)
                yt = torch.from_numpy(np.stack(ys)).to(device)
                lg, _ = ev_model(xt, targets=None)
                assert lg is not None
                wt_nll += float(
                    F.cross_entropy(
                        lg.float().reshape(-1, lg.size(-1)), yt.reshape(-1), reduction="sum"
                    ).item()
                )
                wt_toks += int(yt.numel())
            wt103_tokens_eval = wt_toks
            wt103_ppl = round(math.exp(min(wt_nll / float(max(1, wt_toks)), 100.0)), 4)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32

    del ev_model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "fineweb_val_loss": round(fineweb_val_loss, 6),
        "fineweb_val_batches": int(val_batches),
        "fineweb_val_tokens": int(val_batches * VAL_BATCH_SIZE * SEQ_LEN),
        "lambada_ppl": round(lambada_ppl, 4),
        "lambada_acc": round(exact_hits / float(total), 6),
        "lambada_exact_hits": int(exact_hits),
        "lambada_examples": int(total),
        "lambada_mean_word_nll": round(mean_nll, 6),
        "lambada_nonfinite_logits": int(nonfinite),
        "lambada_max_batched_diff": round(max_pdiff, 8),
        "wikitext103_val_ppl": wt103_ppl,
        "wikitext103_val_tokens": int(wt103_tokens_eval),
        "eval_wall_s": round(time.perf_counter() - t0, 2),
    }


def _build_fp32_adamw(model: nn.Module) -> torch.optim.Optimizer:
    decay_ps, nodecay_ps = [], []
    seen: set[int] = set()
    for _, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim >= 2:
            decay_ps.append(p)
        else:
            nodecay_ps.append(p)
    groups = [
        {"params": decay_ps, "weight_decay": WEIGHT_DECAY},
        {"params": nodecay_ps, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=MAX_LR, betas=BETAS, eps=EPS, fused=True)


def _build_zipsr_bundle(
    model: nn.Module,
    *,
    mode: str,
    grad_accum: int,
    monitor: za.ZipSRMonitor,
    seed: int,
) -> za.ZipSRBundle:
    return za.build_zipsr_adamw(
        model,
        mode=mode,
        lr=MAX_LR,
        betas=BETAS,
        eps=EPS,
        weight_decay=WEIGHT_DECAY,
        promote_embeddings=True,
        promote_norms=True,
        emb_state_fp32=True,
        cautious_2d_only=True,
        grad_accum=grad_accum,
        use_transient_fp32_grad=True,
        scale_grads_by_inv_ga=False,
        max_grad_norm=GRAD_CLIP,
        global_seed=seed,
        monitor=monitor,
        log_grouping_summary=False,
    )


def _hotswap_noeco_to_kahan(
    model: nn.Module,
    ckpt_opt_sd: dict[str, Any],
    *,
    grad_accum: int,
    monitor: za.ZipSRMonitor,
    expected_step: int,
    seed: int,
) -> tuple[za.ZipSRBundle, dict[str, Any]]:
    bundle = _build_zipsr_bundle(
        model, mode="bf16_int8_kahan", grad_accum=grad_accum, monitor=monitor, seed=seed
    )
    bundle.optimizer.load_state_dict(ckpt_opt_sd, load_hparams=False, strict_meta=False)

    kahan_tensors = 0
    preserved_steps: set[int] = set()
    preserved_quant_keys_ok = True
    for p in model.parameters():
        st = bundle.optimizer.state.get(p)
        if st is None:
            continue
        if "step" in st:
            preserved_steps.add(
                int(st["step"].item() if isinstance(st["step"], torch.Tensor) else st["step"])
            )
        if "m_q" in st and p.dtype == torch.bfloat16:
            for req_k in ("m_q", "m_scale", "v_q", "v_scale"):
                if req_k not in st:
                    preserved_quant_keys_ok = False
            st["kahan_i8"] = torch.zeros(p.numel(), dtype=torch.int8, device=p.device)
            kahan_tensors += 1
    if hasattr(bundle.optimizer, "_mt_cache"):
        bundle.optimizer._mt_cache.clear()

    assert preserved_quant_keys_ok, "Hot-swap missing quantized m/v state keys!"
    assert kahan_tensors > 0, "Hot-swap found zero 2D BF16 quantized tensors!"
    assert preserved_steps == {expected_step}, (
        f"Hot-swap step mismatch: {preserved_steps} != {{{expected_step}}}"
    )
    return bundle, {
        "kahan_tensors_zero_inited": kahan_tensors,
        "preserved_steps": sorted(preserved_steps),
        "preserved_quant_keys_ok": preserved_quant_keys_ok,
    }


def _save_checkpoint(
    path: Path,
    *,
    arm: str,
    step: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    reader: BinShardReader,
    nonfinite_steps: int,
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "arm": arm,
        "step": int(step),
        "nonfinite_steps": int(nonfinite_steps),
        "reader_state": reader.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
    }
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)
    del payload


def _pick_micro_batch_config(device: torch.device) -> tuple[int, int, bool]:
    vram_gib = torch.cuda.get_device_properties(device).total_memory / float(1024**3)
    if vram_gib >= 70.0:
        return 64, 8, False  # A100-80GB: 64 * 8 * 1024 = 524,288, no grad_ckpt
    return 32, 16, False  # A100-40GB: 32 * 16 * 1024 = 524,288, no grad_ckpt


def _drain_sub_ulp_ratio(monitor: za.ZipSRMonitor | None) -> float | None:
    if monitor is None:
        return None
    rows = monitor.drain()
    vals = [
        float(r["zipsr/sub_ulp_update_ratio"]) for r in rows if "zipsr/sub_ulp_update_ratio" in r
    ]
    if not vals:
        return None
    return round(statistics.mean(vals), 6)


def run_preflight(
    device: torch.device,
    *,
    work_dir: Path,
    ckpt_dir: Path,
    data_dir: Path,
    seed: int,
) -> dict[str, Any]:
    print("=== PREFLIGHT START ===", flush=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    ensure_fineweb_shards(data_dir, n_train=2)
    train_shards = _train_shards(data_dir)
    lam_items = load_lambada_openai_items()
    wt_toks = load_wikitext103_val_tokens()

    mbs, ga, use_gc = _pick_micro_batch_config(device)
    assert mbs * ga * SEQ_LEN == GLOBAL_BATCH_TOKENS
    props = torch.cuda.get_device_properties(device)
    du = shutil.disk_usage(work_dir)

    def _bench_mode(label: str, kind: str) -> dict[str, Any]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch._dynamo.reset()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        model = GPT2Small124M(chunked_ce_tokens=0, init_seed=seed).to(device)
        model.use_grad_ckpt = use_gc
        reader = BinShardReader(train_shards[:2], mbs, SEQ_LEN)

        monitor = None
        bundle = None
        opt = None
        ema_pw = None
        ema_ed = None
        if kind == "fp32":
            model.mixed_emb32 = False
            opt = _build_fp32_adamw(model)
        else:
            model.mixed_emb32 = True
            monitor = za.ZipSRMonitor(device=device, flush_every=10)
            bundle = _build_zipsr_bundle(
                model, mode=kind, grad_accum=ga, monitor=monitor, seed=seed
            )
            opt = bundle.optimizer
            if kind == "bf16_int8_kahan":
                ema_pw = za.HostPolyakEMA(
                    model,
                    mode="polyak_window",
                    window_size=300,
                    update_every=2,
                    restore_row_rms=True,
                )
                ema_ed = za.HostPolyakEMA(
                    model, mode="edm2_power", update_every=2, restore_row_rms=True
                )

        train_model: Any = torch.compile(model)
        step_ms_list: list[float] = []
        losses: list[float] = []
        for s in range(1, 11):
            t0 = time.perf_counter()
            _set_optimizer_lr(opt, wsd_1_sqrt_lr(s))
            if kind == "fp32":
                opt.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for gi in range(ga):
                x, y = reader.next_microbatch(device)
                if bundle is not None and bundle.controller is not None:
                    with bundle.controller.microstep_context(gi):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, loss = train_model(x, y)
                        assert loss is not None
                        (loss / float(ga)).backward()
                        loss_acc += float(loss.item()) / float(ga)
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, loss = train_model(x, y)
                    assert loss is not None
                    (loss / float(ga)).backward()
                    loss_acc += float(loss.item()) / float(ga)
            if bundle is not None and bundle.controller is not None:
                bundle.controller.step()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                opt.step()
            if ema_pw is not None:
                ema_pw.update(s)
            if ema_ed is not None:
                ema_ed.update(s)
            torch.cuda.synchronize(device)
            step_ms_list.append((time.perf_counter() - t0) * 1000.0)
            losses.append(loss_acc)

        if ema_pw is not None:
            ema_pw.wait()
            ema_pw.close()
        if ema_ed is not None:
            ema_ed.wait()
            ema_ed.close()
        sub_ulp = _drain_sub_ulp_ratio(monitor)
        steady_ms = statistics.median(step_ms_list[3:])
        pk_alloc = torch.cuda.max_memory_allocated(device) / float(1024**3)
        pk_resv = torch.cuda.max_memory_reserved(device) / float(1024**3)

        hotswap_info = None
        if kind == "bf16_sr_noeco":
            # Verify 2-step hot-swap on full 124M model right here in preflight!
            sd_noeco = opt.state_dict()
            assert bundle is not None and bundle.controller is not None
            bundle.controller.remove_hooks()
            mon_k = za.ZipSRMonitor(device=device, flush_every=2)
            bk, hs_meta = _hotswap_noeco_to_kahan(
                model, sd_noeco, grad_accum=ga, monitor=mon_k, expected_step=10, seed=seed
            )
            for s2 in (11, 12):
                _set_optimizer_lr(bk.optimizer, wsd_1_sqrt_lr(s2))
                for gi in range(ga):
                    x, y = reader.next_microbatch(device)
                    with bk.controller.microstep_context(gi):
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            _, loss = model(x, y)
                        assert loss is not None and torch.isfinite(loss)
                        (loss / float(ga)).backward()
                bk.controller.step()
            nz_list, post_steps = [], set()
            for p in model.parameters():
                st = bk.optimizer.state.get(p)
                if st and "kahan_i8" in st:
                    nz_list.append(int((st["kahan_i8"] != 0).sum().item()))
                    post_steps.add(
                        int(
                            st["step"].item()
                            if isinstance(st["step"], torch.Tensor)
                            else st["step"]
                        )
                    )
            assert all(nz > 0 for nz in nz_list) and post_steps == {12}
            bk.controller.remove_hooks()
            hotswap_info = {
                **hs_meta,
                "post_2step_steps": sorted(post_steps),
                "post_2step_min_nonzero_kahan_i8": min(nz_list),
                "post_2step_total_nonzero_kahan_i8": sum(nz_list),
                "verified_ok": True,
            }
        elif bundle is not None and bundle.controller is not None:
            bundle.controller.remove_hooks()

        del train_model, opt, bundle, model
        gc.collect()
        torch.cuda.empty_cache()

        out = {
            "label": label,
            "mode": kind,
            "mbs": mbs,
            "grad_accum": ga,
            "steady_step_ms": round(steady_ms, 2),
            "steady_tok_per_s": round(GLOBAL_BATCH_TOKENS / (steady_ms / 1000.0), 1),
            "loss_step1": round(losses[0], 5),
            "loss_step10": round(losses[-1], 5),
            "sub_ulp_update_ratio": sub_ulp,
            "peak_alloc_gib": round(pk_alloc, 3),
            "peak_resv_gib": round(pk_resv, 3),
        }
        if hotswap_info is not None:
            out["hotswap_124m_check"] = hotswap_info
        print(f"[PREFLIGHT {label}] {json.dumps(out)}", flush=True)
        return out

    b_fp32 = _bench_mode("FP32_AdamW_fused", "fp32")
    b_noeco = _bench_mode("ZipSR_bf16_sr_noeco", "bf16_sr_noeco")
    b_kahan = _bench_mode("ZipSR_bf16_int8_kahan_plus_2EMA", "bf16_int8_kahan")

    # Estimate total Phase 1 wall time (3400 trunk + 3*600 cooldown + 4000 FP32 + ~28 evals @ ~35s)
    est_train_s = (
        3400.0 * (b_noeco["steady_step_ms"] / 1000.0)
        + 2.0 * 600.0 * (b_noeco["steady_step_ms"] / 1000.0)
        + 600.0 * (b_kahan["steady_step_ms"] / 1000.0)
        + 4000.0 * (b_fp32["steady_step_ms"] / 1000.0)
    )
    est_eval_s = 30.0 * 35.0
    est_total_h = round((est_train_s + est_eval_s) / 3600.0, 2)

    report = {
        "schema_version": "zipsr_wsd_a100_preflight.v1",
        "timestamp_utc": _now_utc_iso(),
        "host_platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "zipsr_adamw_version": getattr(za, "__version__", "unknown"),
        "gpu_name": props.name,
        "gpu_vram_gib": round(props.total_memory / float(1024**3), 2),
        "gpu_sm": f"{props.major}.{props.minor}",
        "disk_work_dir_free_gib": round(du.free / float(1024**3), 2),
        "work_dir": str(work_dir),
        "ckpt_dir": str(ckpt_dir),
        "data_dir": str(data_dir),
        "model_params": sum(p.numel() for p in GPT2Small124M().parameters()),
        "lambada_examples": len(lam_items),
        "wikitext103_val_tokens": int(len(wt_toks)),
        "selected_config": {
            "mbs": mbs,
            "grad_accum": ga,
            "grad_ckpt": use_gc,
            "global_batch_tokens": GLOBAL_BATCH_TOKENS,
        },
        "lr_schedule": LR_SCHEDULE_DESC,
        "benchmarks": {
            "fp32_adamw": b_fp32,
            "bf16_sr_noeco": b_noeco,
            "bf16_int8_kahan_plus_2ema": b_kahan,
        },
        "estimated_phase1_total_hours": est_total_h,
        "preflight_pass": True,
    }
    _atomic_write_json(work_dir / "preflight_a100.json", report)
    print(f"=== PREFLIGHT PASS | est_phase1={est_total_h}h ===", flush=True)
    return report


def run_training_segment(
    *,
    arm: str,
    mode: str,
    start_step: int,
    end_step: int,
    resume_ckpt: Path | None,
    hotswap_to_kahan: bool,
    enable_polyak: bool,
    enable_edm2: bool,
    eval_steps: set[int],
    save_s3400_path: Path | None,
    save_s4000_path: Path | None,
    val_reader: BinShardReader,
    lambada_items: list[dict[str, Any]],
    wt103_tokens: np.ndarray,
    device: torch.device,
    mbs: int,
    ga: int,
    use_gc: bool,
    work_dir: Path,
    ckpt_dir: Path,
    train_shards: list[Path],
    seed: int,
) -> dict[str, Any]:
    """Train one arm segment with periodic 500-step checkpointing, idempotent resume, and annealing evals."""
    arm_done_json = work_dir / f"arm_{arm}_result.json"
    if arm_done_json.is_file():
        print(f"[RESUME SKIP] Arm {arm} already completed -> {arm_done_json.name}", flush=True)
        return json.loads(arm_done_json.read_text(encoding="utf-8"))

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    model = GPT2Small124M(chunked_ce_tokens=0, init_seed=seed).to(device)
    model.use_grad_ckpt = use_gc
    model.mixed_emb32 = mode != "fp32"
    reader = BinShardReader(train_shards, mbs, SEQ_LEN)

    # Check for an existing periodic resume checkpoint for THIS arm first!
    periodic_ckpts = sorted(ckpt_dir.glob(f"ckpt_{arm}_s*.pt"))
    active_resume: Path | None = None
    resumed_from_periodic = False
    if periodic_ckpts:
        # Pick highest step <= end_step
        best_s = -1
        for cp in periodic_ckpts:
            try:
                st_num = int(cp.stem.split("_s")[-1])
                if start_step <= st_num <= end_step and st_num > best_s:
                    best_s = st_num
                    active_resume = cp
            except ValueError:
                continue
        if active_resume is not None:
            resumed_from_periodic = True
    if active_resume is None and resume_ckpt is not None:
        active_resume = resume_ckpt

    monitor = za.ZipSRMonitor(device=device, flush_every=50) if mode != "fp32" else None
    bundle: za.ZipSRBundle | None = None
    hotswap_audit: dict[str, Any] | None = None
    saved_ema_pw: dict[str, Any] | None = None
    saved_ema_ed: dict[str, Any] | None = None
    nonfinite_steps = 0
    cur_step = start_step - 1

    if active_resume is not None:
        print(
            f"[{arm}] Loading checkpoint {active_resume.name} (periodic={resumed_from_periodic})...",
            flush=True,
        )
        ck = torch.load(active_resume, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"], strict=True)
        assert model.lm_head.weight.data_ptr() == model.wte.weight.data_ptr()
        reader.load_state_dict(ck["reader_state"])
        if "torch_rng" in ck:
            torch.set_rng_state(ck["torch_rng"])
        if "cuda_rng" in ck:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        cur_step = int(ck["step"])
        nonfinite_steps = int(ck.get("nonfinite_steps", 0))
        if resumed_from_periodic:
            saved_ema_pw = ck.get("ema_pw")
            saved_ema_ed = ck.get("ema_ed")
        if mode == "fp32":
            opt = _build_fp32_adamw(model)
            opt.load_state_dict(ck["optimizer"])
        elif hotswap_to_kahan and not resumed_from_periodic:
            assert monitor is not None
            bundle, hotswap_audit = _hotswap_noeco_to_kahan(
                model,
                ck["optimizer"],
                grad_accum=ga,
                monitor=monitor,
                expected_step=cur_step,
                seed=seed,
            )
            opt = bundle.optimizer
        else:
            assert monitor is not None
            bundle = _build_zipsr_bundle(
                model, mode=mode, grad_accum=ga, monitor=monitor, seed=seed
            )
            bundle.optimizer.load_state_dict(ck["optimizer"], load_hparams=False, strict_meta=False)
            opt = bundle.optimizer
        del ck
        gc.collect()
    else:
        if mode == "fp32":
            opt = _build_fp32_adamw(model)
        else:
            assert monitor is not None
            bundle = _build_zipsr_bundle(
                model, mode=mode, grad_accum=ga, monitor=monitor, seed=seed
            )
            opt = bundle.optimizer

    torch._dynamo.reset()
    train_model: Any = torch.compile(model)

    ema_pw = (
        za.HostPolyakEMA(
            model, mode="polyak_window", window_size=300, update_every=2, restore_row_rms=True
        )
        if enable_polyak
        else None
    )
    ema_ed = (
        za.HostPolyakEMA(model, mode="edm2_power", update_every=2, restore_row_rms=True)
        if enable_edm2
        else None
    )
    if ema_pw is not None and saved_ema_pw is not None:
        ema_pw.load_state_dict(saved_ema_pw)
    if ema_ed is not None and saved_ema_ed is not None:
        ema_ed.load_state_dict(saved_ema_ed)
    del saved_ema_pw, saved_ema_ed

    step_times_ms: list[float] = []
    anneal_records: list[dict[str, Any]] = []
    t_arm = time.perf_counter()

    def _run_eval_point(model_obj: nn.Module, step_num: int, is_final: bool) -> None:
        v_batches = FULL_VAL_BATCHES if (step_num in (3400, 4000) or is_final) else FAST_VAL_BATCHES
        wt_in = wt103_tokens if (step_num == 4000 or is_final) else None

        # Raw model endpoint
        raw_sd = _extract_model_sd_fp32(model_obj)
        raw_ev = eval_state_dict(
            raw_sd,
            val_reader=val_reader,
            val_batches=v_batches,
            lambada_items=lambada_items,
            wt103_tokens=wt_in,
            device=device,
        )
        raw_rec = {
            "arm": arm,
            "variant": "raw",
            "step": step_num,
            "timestamp_utc": _now_utc_iso(),
            **raw_ev,
        }
        anneal_records.append(raw_rec)
        _append_jsonl(work_dir / "annealing_eval.jsonl", raw_rec)
        print(
            f"[EVAL {arm}:raw s={step_num}] fw_val={raw_ev['fineweb_val_loss']:.5f} "
            f"lam_ppl={raw_ev['lambada_ppl']:.4f} lam_hits={raw_ev['lambada_exact_hits']}/5153 "
            f"wt103={raw_ev['wikitext103_val_ppl']} wall={raw_ev['eval_wall_s']}s",
            flush=True,
        )

        # Parallel HostPolyakEMA shadows
        for ema_name, ema_obj in (("polyak_window", ema_pw), ("edm2_power", ema_ed)):
            if ema_obj is None:
                continue
            # Evaluate polyak_window across annealing curve, and edm2_power at step 4000 (and 3700)
            if ema_name == "edm2_power" and step_num not in (3700, 4000):
                continue
            ema_fp32_sd = _ema_export_fp32_sd(ema_obj)
            ev_fp32 = eval_state_dict(
                ema_fp32_sd,
                val_reader=val_reader,
                val_batches=v_batches,
                lambada_items=lambada_items,
                wt103_tokens=wt_in,
                device=device,
            )
            r_fp32 = {
                "arm": arm,
                "variant": f"{ema_name}_fp32",
                "step": step_num,
                "timestamp_utc": _now_utc_iso(),
                **ev_fp32,
            }
            anneal_records.append(r_fp32)
            _append_jsonl(work_dir / "annealing_eval.jsonl", r_fp32)
            print(
                f"[EVAL {arm}:{ema_name}_fp32 s={step_num}] fw_val={ev_fp32['fineweb_val_loss']:.5f} "
                f"lam_ppl={ev_fp32['lambada_ppl']:.4f} lam_hits={ev_fp32['lambada_exact_hits']}/5153 "
                f"wt103={ev_fp32['wikitext103_val_ppl']}",
                flush=True,
            )

            # At final step 4000, ALSO evaluate BF16-rounded 2D weights per spec!
            if step_num == 4000:
                ema_bf16_sd = _round_2d_trunk_to_bf16_sd(ema_fp32_sd)
                ev_bf16 = eval_state_dict(
                    ema_bf16_sd,
                    val_reader=val_reader,
                    val_batches=FULL_VAL_BATCHES,
                    lambada_items=lambada_items,
                    wt103_tokens=wt103_tokens,
                    device=device,
                )
                r_bf16 = {
                    "arm": arm,
                    "variant": f"{ema_name}_bf16_2d",
                    "step": step_num,
                    "timestamp_utc": _now_utc_iso(),
                    **ev_bf16,
                }
                anneal_records.append(r_bf16)
                _append_jsonl(work_dir / "annealing_eval.jsonl", r_bf16)
                print(
                    f"[EVAL {arm}:{ema_name}_bf16_2d s={step_num}] fw_val={ev_bf16['fineweb_val_loss']:.5f} "
                    f"lam_ppl={ev_bf16['lambada_ppl']:.4f} lam_hits={ev_bf16['lambada_exact_hits']}/5153 "
                    f"wt103={ev_bf16['wikitext103_val_ppl']}",
                    flush=True,
                )
                # Save final FP32 shadow checkpoint for layer-swap diagnostic if needed
                sh_ckpt = ckpt_dir / f"ckpt_{arm}_{ema_name}_fp32_s4000.pt"
                torch.save(
                    {"arm": arm, "variant": f"{ema_name}_fp32", "step": 4000, "model": ema_fp32_sd},
                    sh_ckpt,
                )

    model.train()
    for step_num in range(cur_step + 1, end_step + 1):
        t_st = time.perf_counter()
        lr_now = wsd_1_sqrt_lr(step_num)
        _set_optimizer_lr(opt, lr_now)
        if mode == "fp32":
            opt.zero_grad(set_to_none=True)

        loss_acc = 0.0
        for gi in range(ga):
            x, y = reader.next_microbatch(device)
            if bundle is not None and bundle.controller is not None:
                with bundle.controller.microstep_context(gi):
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        _, loss = train_model(x, y)
                    assert loss is not None
                    (loss / float(ga)).backward()
                    loss_acc += float(loss.item()) / float(ga)
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = train_model(x, y)
                assert loss is not None
                (loss / float(ga)).backward()
                loss_acc += float(loss.item()) / float(ga)

        if not math.isfinite(loss_acc):
            nonfinite_steps += 1
            raise RuntimeError(f"Non-finite train loss in {arm} at step {step_num}: {loss_acc}")

        if bundle is not None and bundle.controller is not None:
            step_res = bundle.controller.step()
            gn = float(step_res.get("grad_norm", 0.0))
        else:
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP).item())
            opt.step()

        local_ema_step = step_num - start_step + 1
        if ema_pw is not None:
            ema_pw.update(local_ema_step)
        if ema_ed is not None:
            ema_ed.update(local_ema_step)

        # 2-step Kahan hot-swap verification right at step 3402
        if hotswap_audit is not None and step_num == start_step + 1:
            nz_list, post_steps = [], set()
            for p in model.parameters():
                st = opt.state.get(p)
                if st and "kahan_i8" in st:
                    nz_list.append(int((st["kahan_i8"] != 0).sum().item()))
                    post_steps.add(
                        int(
                            st["step"].item()
                            if isinstance(st["step"], torch.Tensor)
                            else st["step"]
                        )
                    )
            assert all(nz > 0 for nz in nz_list), (
                f"Hot-swap kahan_i8 remained zero at step {step_num}!"
            )
            assert post_steps == {step_num}, (
                f"Hot-swap step counter mismatch: {post_steps} vs {step_num}"
            )
            hotswap_audit["sanity_2step_verified"] = True
            hotswap_audit["sanity_2step_step"] = step_num
            hotswap_audit["sanity_2step_min_nonzero_kahan_i8"] = min(nz_list)
            hotswap_audit["sanity_2step_total_nonzero_kahan_i8"] = sum(nz_list)
            print(f"[HOTSWAP 2-STEP OK {arm}] {json.dumps(hotswap_audit)}", flush=True)

        step_ms = (time.perf_counter() - t_st) * 1000.0
        step_times_ms.append(step_ms)

        if step_num % 50 == 0 or step_num in (start_step, end_step):
            torch.cuda.synchronize(device)
            pk_alloc = torch.cuda.max_memory_allocated(device) / float(1024**3)
            pk_resv = torch.cuda.max_memory_reserved(device) / float(1024**3)
            sub_ulp = _drain_sub_ulp_ratio(monitor)
            med_ms = statistics.median(step_times_ms[-50:])
            tok_s = GLOBAL_BATCH_TOKENS / max(1e-6, med_ms / 1000.0)
            tel = {
                "timestamp_utc": _now_utc_iso(),
                "arm": arm,
                "mode": mode,
                "step": int(step_num),
                "train_loss": round(loss_acc, 6),
                "lr": round(lr_now, 8),
                "grad_norm": round(gn, 6),
                "sub_ulp_update_ratio": sub_ulp,
                "nonfinite_steps": int(nonfinite_steps),
                "step_ms": round(med_ms, 2),
                "tok_per_s": round(tok_s, 1),
                "peak_alloc_gib": round(pk_alloc, 4),
                "peak_resv_gib": round(pk_resv, 4),
            }
            _append_jsonl(work_dir / "telemetry.jsonl", tel)
            print(
                f"[{arm} s={step_num:04d}/{end_step}] loss={loss_acc:.5f} lr={lr_now:.6f} "
                f"gn={gn:.4f} sub_ulp={sub_ulp} ms={med_ms:.1f} tok/s={tok_s:.0f} "
                f"pk_res={pk_resv:.2f}GiB",
                flush=True,
            )

        # Periodic 500-step checkpointing + special s3400 / s4000 checkpoints
        if step_num % 500 == 0 and step_num < end_step:
            extra_ck: dict[str, Any] = {}
            if ema_pw is not None:
                ema_pw.wait()
                extra_ck["ema_pw"] = ema_pw.state_dict()
            if ema_ed is not None:
                ema_ed.wait()
                extra_ck["ema_ed"] = ema_ed.state_dict()
            _save_checkpoint(
                ckpt_dir / f"ckpt_{arm}_s{step_num:04d}.pt",
                arm=arm,
                step=step_num,
                model=model,
                optimizer=opt,
                reader=reader,
                nonfinite_steps=nonfinite_steps,
                extra=extra_ck or None,
            )
            print(f"[CKPT SAVED] ckpt_{arm}_s{step_num:04d}.pt", flush=True)

        if step_num == 3400 and save_s3400_path is not None:
            _save_checkpoint(
                save_s3400_path,
                arm=arm,
                step=3400,
                model=model,
                optimizer=opt,
                reader=reader,
                nonfinite_steps=nonfinite_steps,
            )
            print(f"[CKPT SAVED] {save_s3400_path.name}", flush=True)

        if step_num == 4000 and save_s4000_path is not None:
            _save_checkpoint(
                save_s4000_path,
                arm=arm,
                step=4000,
                model=model,
                optimizer=opt,
                reader=reader,
                nonfinite_steps=nonfinite_steps,
            )
            print(f"[CKPT SAVED] {save_s4000_path.name}", flush=True)

        if step_num in eval_steps:
            _run_eval_point(model, step_num, is_final=(step_num == end_step))
            model.train()

    if ema_pw is not None:
        ema_pw.wait()
        ema_pw.close()
    if ema_ed is not None:
        ema_ed.wait()
        ema_ed.close()
    if bundle is not None and bundle.controller is not None:
        bundle.controller.remove_hooks()

    torch.cuda.synchronize(device)
    pk_alloc = torch.cuda.max_memory_allocated(device) / float(1024**3)
    pk_resv = torch.cuda.max_memory_reserved(device) / float(1024**3)
    med_ms = (
        statistics.median(step_times_ms[5:])
        if len(step_times_ms) > 10
        else (statistics.median(step_times_ms) if step_times_ms else 0.0)
    )
    tok_s = GLOBAL_BATCH_TOKENS / max(1e-6, med_ms / 1000.0) if med_ms > 0 else 0.0

    del train_model, opt, bundle, model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "arm": arm,
        "mode": mode,
        "start_step": int(start_step),
        "end_step": int(end_step),
        "nonfinite_steps": int(nonfinite_steps),
        "median_step_ms": round(med_ms, 2),
        "median_tok_per_s": round(tok_s, 1),
        "peak_alloc_gib": round(pk_alloc, 4),
        "peak_resv_gib": round(pk_resv, 4),
        "wall_s": round(time.perf_counter() - t_arm, 2),
        "hotswap_audit": hotswap_audit,
        "annealing_evals": anneal_records,
        "timestamp_utc": _now_utc_iso(),
    }
    _atomic_write_json(arm_done_json, res)
    return res


def run_layer_swap_diagnostic(
    fp32_sd: dict[str, torch.Tensor],
    zipsr_sd: dict[str, torch.Tensor],
    best_label: str,
    *,
    work_dir: Path,
    val_reader: BinShardReader,
    lambada_items: list[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Swap emb / attn / mlp / ln groups one at a time from P1-FP32 into best ZipSR endpoint."""
    print(f"=== RUNNING LAYER-BY-LAYER FP32 SWAP DIAGNOSTIC (target={best_label}) ===", flush=True)
    groups: dict[str, Any] = {
        "emb_wte_wpe_lmhead": lambda k: k in EMB_NAMES,
        "attn_all_blocks": lambda k: ".attn." in k,
        "mlp_all_blocks": lambda k: ".mlp." in k,
        "layernorms_all": lambda k: "ln_" in k,
    }
    diag: dict[str, Any] = {"target_zipsr_arm": best_label, "swaps": {}}
    base_ev = eval_state_dict(
        zipsr_sd,
        val_reader=val_reader,
        val_batches=FULL_VAL_BATCHES,
        lambada_items=lambada_items,
        wt103_tokens=None,
        device=device,
    )
    diag["base_zipsr"] = base_ev
    for gname, pred in groups.items():
        hybrid = {k: v.clone() for k, v in zipsr_sd.items()}
        swapped_keys = 0
        for k in list(hybrid.keys()):
            if pred(k) and k in fp32_sd:
                hybrid[k] = fp32_sd[k].float().clone()
                swapped_keys += 1
        hybrid["lm_head.weight"] = hybrid["wte.weight"]
        ev = eval_state_dict(
            hybrid,
            val_reader=val_reader,
            val_batches=FULL_VAL_BATCHES,
            lambada_items=lambada_items,
            wt103_tokens=None,
            device=device,
        )
        ev["swapped_tensor_count"] = swapped_keys
        ev["delta_lambada_ppl_vs_base_zipsr"] = round(ev["lambada_ppl"] - base_ev["lambada_ppl"], 4)
        ev["delta_fineweb_val_vs_base_zipsr"] = round(
            ev["fineweb_val_loss"] - base_ev["fineweb_val_loss"], 6
        )
        diag["swaps"][gname] = ev
        print(
            f"[LAYER_SWAP {gname}] lam_ppl={ev['lambada_ppl']:.4f} (delta={ev['delta_lambada_ppl_vs_base_zipsr']:+.4f}) "
            f"fw_val={ev['fineweb_val_loss']:.5f}",
            flush=True,
        )
    _atomic_write_json(work_dir / "layer_swap_diagnostic.json", diag)
    return diag


def run_phase1_full(
    device: torch.device,
    *,
    work_dir: Path,
    ckpt_dir: Path,
    data_dir: Path,
    seed: int,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    ensure_fineweb_shards(data_dir, n_train=21)
    val_shard = _val_shard(data_dir)
    train_shards = _train_shards(data_dir)
    lam_items = load_lambada_openai_items()
    wt_toks = load_wikitext103_val_tokens()
    val_reader = BinShardReader([val_shard], VAL_BATCH_SIZE, SEQ_LEN)
    mbs, ga, use_gc = _pick_micro_batch_config(device)
    assert mbs * ga * SEQ_LEN == GLOBAL_BATCH_TOKENS

    props = torch.cuda.get_device_properties(device)
    summary: dict[str, Any] = {
        "schema_version": "zipsr_wsd_a100_phase1_summary.v1",
        "started_utc": _now_utc_iso(),
        "gpu_name": props.name,
        "gpu_vram_gib": round(props.total_memory / float(1024**3), 2),
        "torch_version": torch.__version__,
        "zipsr_adamw_version": getattr(za, "__version__", "unknown"),
        "lr_schedule": LR_SCHEDULE_DESC,
        "seed": seed,
        "mbs": mbs,
        "grad_accum": ga,
        "execution_order": ["P1-Trunk", "P1-C0", "P1-C1", "P1-C2_C3", "P1-FP32"],
        "arms": {},
        "completed": False,
    }
    _atomic_write_json(work_dir / "phase1_summary.json", summary)

    ckpt_zipsr_s3400 = ckpt_dir / "ckpt_zipsr_s3400.pt"
    ckpt_fp32_s3400 = ckpt_dir / "ckpt_fp32_s3400.pt"
    ckpt_fp32_s4000 = ckpt_dir / "ckpt_fp32_s4000.pt"

    # 1. P1-Trunk (steps 1..3400, bf16_sr_noeco)
    summary["arms"]["P1-Trunk"] = run_training_segment(
        arm="P1-Trunk",
        mode="bf16_sr_noeco",
        start_step=1,
        end_step=3400,
        resume_ckpt=None,
        hotswap_to_kahan=False,
        enable_polyak=False,
        enable_edm2=False,
        eval_steps={3400},
        save_s3400_path=ckpt_zipsr_s3400,
        save_s4000_path=None,
        val_reader=val_reader,
        lambada_items=lam_items,
        wt103_tokens=wt_toks,
        device=device,
        mbs=mbs,
        ga=ga,
        use_gc=use_gc,
        work_dir=work_dir,
        ckpt_dir=ckpt_dir,
        train_shards=train_shards,
        seed=seed,
    )
    _atomic_write_json(work_dir / "phase1_summary.json", summary)

    # 2. P1-C0 (steps 3401..4000, bf16_sr_noeco, no EMA)
    summary["arms"]["P1-C0"] = run_training_segment(
        arm="P1-C0",
        mode="bf16_sr_noeco",
        start_step=3401,
        end_step=4000,
        resume_ckpt=ckpt_zipsr_s3400,
        hotswap_to_kahan=False,
        enable_polyak=False,
        enable_edm2=False,
        eval_steps={3500, 3600, 3700, 3800, 3900, 4000},
        save_s3400_path=None,
        save_s4000_path=ckpt_dir / "ckpt_c0_s4000.pt",
        val_reader=val_reader,
        lambada_items=lam_items,
        wt103_tokens=wt_toks,
        device=device,
        mbs=mbs,
        ga=ga,
        use_gc=use_gc,
        work_dir=work_dir,
        ckpt_dir=ckpt_dir,
        train_shards=train_shards,
        seed=seed,
    )
    _atomic_write_json(work_dir / "phase1_summary.json", summary)

    # 3. P1-C1 (steps 3401..4000, bf16_sr_noeco + HostPolyakEMA polyak_window & edm2_power)
    summary["arms"]["P1-C1"] = run_training_segment(
        arm="P1-C1",
        mode="bf16_sr_noeco",
        start_step=3401,
        end_step=4000,
        resume_ckpt=ckpt_zipsr_s3400,
        hotswap_to_kahan=False,
        enable_polyak=True,
        enable_edm2=True,
        eval_steps={3500, 3600, 3700, 3800, 3900, 4000},
        save_s3400_path=None,
        save_s4000_path=ckpt_dir / "ckpt_c1_raw_s4000.pt",
        val_reader=val_reader,
        lambada_items=lam_items,
        wt103_tokens=wt_toks,
        device=device,
        mbs=mbs,
        ga=ga,
        use_gc=use_gc,
        work_dir=work_dir,
        ckpt_dir=ckpt_dir,
        train_shards=train_shards,
        seed=seed,
    )
    _atomic_write_json(work_dir / "phase1_summary.json", summary)

    # 4. P1-C2 & P1-C3 (steps 3401..4000, hot-swap bf16_int8_kahan + HostPolyakEMA polyak_window)
    summary["arms"]["P1-C2_C3"] = run_training_segment(
        arm="P1-C2_C3",
        mode="bf16_int8_kahan",
        start_step=3401,
        end_step=4000,
        resume_ckpt=ckpt_zipsr_s3400,
        hotswap_to_kahan=True,
        enable_polyak=True,
        enable_edm2=False,
        eval_steps={3500, 3600, 3700, 3800, 3900, 4000},
        save_s3400_path=None,
        save_s4000_path=ckpt_dir / "ckpt_c2_s4000.pt",
        val_reader=val_reader,
        lambada_items=lam_items,
        wt103_tokens=wt_toks,
        device=device,
        mbs=mbs,
        ga=ga,
        use_gc=use_gc,
        work_dir=work_dir,
        ckpt_dir=ckpt_dir,
        train_shards=train_shards,
        seed=seed,
    )
    _atomic_write_json(work_dir / "phase1_summary.json", summary)

    # 5. P1-FP32 (steps 1..4000, torch.optim.AdamW fused=True)
    summary["arms"]["P1-FP32"] = run_training_segment(
        arm="P1-FP32",
        mode="fp32",
        start_step=1,
        end_step=4000,
        resume_ckpt=None,
        hotswap_to_kahan=False,
        enable_polyak=False,
        enable_edm2=False,
        eval_steps=set(ANNEAL_EVAL_STEPS),
        save_s3400_path=ckpt_fp32_s3400,
        save_s4000_path=ckpt_fp32_s4000,
        val_reader=val_reader,
        lambada_items=lam_items,
        wt103_tokens=wt_toks,
        device=device,
        mbs=mbs,
        ga=ga,
        use_gc=use_gc,
        work_dir=work_dir,
        ckpt_dir=ckpt_dir,
        train_shards=train_shards,
        seed=seed,
    )

    # Collect step 4000 endpoints and compute Go/Stop gate verdict
    def _find_4k(arm_key: str, variant: str) -> dict[str, Any] | None:
        for r in summary["arms"][arm_key]["annealing_evals"]:
            if int(r["step"]) == 4000 and str(r["variant"]) == variant:
                return r
        return None

    fp32_4k = _find_4k("P1-FP32", "raw")
    assert fp32_4k is not None
    endpoints = {
        "P1-FP32": fp32_4k,
        "P1-C0_raw": _find_4k("P1-C0", "raw"),
        "P1-C1_polyak_fp32": _find_4k("P1-C1", "polyak_window_fp32"),
        "P1-C1_polyak_bf16_2d": _find_4k("P1-C1", "polyak_window_bf16_2d"),
        "P1-C1_edm2_fp32": _find_4k("P1-C1", "edm2_power_fp32"),
        "P1-C1_edm2_bf16_2d": _find_4k("P1-C1", "edm2_power_bf16_2d"),
        "P1-C2_kahan_raw": _find_4k("P1-C2_C3", "raw"),
        "P1-C3_kahan_polyak_fp32": _find_4k("P1-C2_C3", "polyak_window_fp32"),
        "P1-C3_kahan_polyak_bf16_2d": _find_4k("P1-C2_C3", "polyak_window_bf16_2d"),
    }
    eligible_keys = [
        "P1-C1_polyak_fp32",
        "P1-C1_polyak_bf16_2d",
        "P1-C1_edm2_fp32",
        "P1-C1_edm2_bf16_2d",
        "P1-C2_kahan_raw",
        "P1-C3_kahan_polyak_fp32",
        "P1-C3_kahan_polyak_bf16_2d",
    ]
    best_key = min(eligible_keys, key=lambda k: float(endpoints[k]["lambada_ppl"]))  # type: ignore[index]
    best_ep = endpoints[best_key]
    assert best_ep is not None
    lam_gap = round(float(best_ep["lambada_ppl"]) - float(fp32_4k["lambada_ppl"]), 4)
    fw_gap = round(float(best_ep["fineweb_val_loss"]) - float(fp32_4k["fineweb_val_loss"]), 6)

    if lam_gap <= 1.5 and fw_gap <= 0.005:
        verdict = "PASS_PARITY"
    elif lam_gap <= 2.5:
        verdict = "PARTIAL_MARGINAL"
    else:
        verdict = "STOP_AND_DIAGNOSE"

    summary["step_4000_endpoints"] = endpoints
    summary["gate_decision"] = {
        "best_zipsr_endpoint": best_key,
        "fp32_lambada_ppl": fp32_4k["lambada_ppl"],
        "best_zipsr_lambada_ppl": best_ep["lambada_ppl"],
        "lambada_ppl_gap": lam_gap,
        "fp32_fineweb_val_loss": fp32_4k["fineweb_val_loss"],
        "best_zipsr_fineweb_val_loss": best_ep["fineweb_val_loss"],
        "fineweb_val_gap": fw_gap,
        "verdict": verdict,
    }

    # Automatic layer-by-layer FP32 swap diagnostic if STOP_AND_DIAGNOSE or PARTIAL_MARGINAL
    if verdict in ("STOP_AND_DIAGNOSE", "PARTIAL_MARGINAL"):
        ckpt_map = {
            "P1-C1_polyak_fp32": ckpt_dir / "ckpt_P1-C1_polyak_window_fp32_s4000.pt",
            "P1-C1_polyak_bf16_2d": ckpt_dir / "ckpt_P1-C1_polyak_window_fp32_s4000.pt",
            "P1-C1_edm2_fp32": ckpt_dir / "ckpt_P1-C1_edm2_power_fp32_s4000.pt",
            "P1-C1_edm2_bf16_2d": ckpt_dir / "ckpt_P1-C1_edm2_power_fp32_s4000.pt",
            "P1-C2_kahan_raw": ckpt_dir / "ckpt_c2_s4000.pt",
            "P1-C3_kahan_polyak_fp32": ckpt_dir / "ckpt_P1-C2_C3_polyak_window_fp32_s4000.pt",
            "P1-C3_kahan_polyak_bf16_2d": ckpt_dir / "ckpt_P1-C2_C3_polyak_window_fp32_s4000.pt",
        }
        fp32_sd = torch.load(ckpt_fp32_s4000, map_location="cpu", weights_only=True)["model"]
        zipsr_sd = torch.load(ckpt_map[best_key], map_location="cpu", weights_only=True)["model"]
        if best_key.endswith("_bf16_2d"):
            zipsr_sd = _round_2d_trunk_to_bf16_sd(zipsr_sd)
        summary["layer_swap_diagnostic"] = run_layer_swap_diagnostic(
            fp32_sd,
            zipsr_sd,
            best_key,
            work_dir=work_dir,
            val_reader=val_reader,
            lambada_items=lam_items,
            device=device,
        )

    summary["completed"] = True
    summary["finished_utc"] = _now_utc_iso()
    summary["total_wall_s"] = round(time.perf_counter() - t_all, 2)
    _atomic_write_json(work_dir / "phase1_summary.json", summary)
    (work_dir / "DONE").write_text(f"{verdict}\n", encoding="utf-8")
    print(
        f"=== PHASE 1 COMPLETE | verdict={verdict} | best={best_key} | lam_gap={lam_gap:+.4f} | fw_gap={fw_gap:+.6f} ===",
        flush=True,
    )
    return summary


def main() -> int:
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    ap = argparse.ArgumentParser(
        description="Public CUDA GPT-2 124M 4k WSD ZipSR-AdamW Parity Runner"
    )
    ap.add_argument(
        "--preflight", action="store_true", help="Run 10-step timing/memory/hotswap preflight only."
    )
    ap.add_argument(
        "--run-all", action="store_true", help="Execute full Phase 1 shared-trunk 4k WSD suite."
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=DEFAULT_WORK_DIR,
        help="Output directory for JSON/JSONL logs.",
    )
    ap.add_argument(
        "--ckpt-dir",
        type=Path,
        default=DEFAULT_CKPT_DIR,
        help="Directory for periodic and final checkpoints.",
    )
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Directory for FineWeb-10B binary shards.",
    )
    ap.add_argument(
        "--device", type=str, default="cuda:0", help="CUDA device string (default: cuda:0)."
    )
    ap.add_argument("--seed", type=int, default=SEED, help="Global random seed (default: 42).")
    args = ap.parse_args()

    if not args.preflight and not args.run_all:
        ap.print_help()
        return 2

    work_dir = args.work_dir.expanduser()
    ckpt_dir = args.ckpt_dir.expanduser()
    data_dir = args.data_dir.expanduser()
    seed = int(args.seed)

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    if args.preflight:
        run_preflight(device, work_dir=work_dir, ckpt_dir=ckpt_dir, data_dir=data_dir, seed=seed)
        return 0
    run_phase1_full(device, work_dir=work_dir, ckpt_dir=ckpt_dir, data_dir=data_dir, seed=seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
