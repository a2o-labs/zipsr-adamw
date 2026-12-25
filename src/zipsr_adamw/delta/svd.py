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
"""Pure-PyTorch randomized SVD for post-hoc low-rank delta extraction (zero `numpy`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch


def choose_rank_for_energy(
    singular_values: torch.Tensor,
    energy_threshold: float,
    *,
    max_rank: int | None = None,
    snap_ranks: Sequence[int] | None = None,
    total_energy: float | None = None,
) -> int:
    """Return smallest rank whose cumulative squared singular-value energy meets `energy_threshold`."""
    if not (0.0 < energy_threshold <= 1.0):
        raise ValueError(f"energy_threshold must be in (0, 1], got {energy_threshold}")
    if max_rank is not None and int(max_rank) <= 0:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")
    s = singular_values.to(dtype=torch.float64).reshape(-1)
    if s.numel() == 0:
        return 1
    if not bool(torch.isfinite(s).all().item()):
        raise ValueError("choose_rank_for_energy received non-finite singular values.")
    s_max = float(s.abs().max().item())
    if s_max == 0.0:
        r = 1
    else:
        s_norm = s / s_max
        e = s_norm * s_norm
        if total_energy is not None and total_energy > 0.0:
            denom = float(total_energy) / (s_max * s_max)
            if denom <= 0.0 or not math.isfinite(denom):
                denom = float(e.sum().item())
        else:
            denom = float(e.sum().item())
        if denom <= 0.0:
            r = 1
        else:
            cum = torch.cumsum(e, dim=0) / denom
            hits = torch.nonzero(cum >= float(energy_threshold), as_tuple=False)
            r = int(hits[0].item()) + 1 if hits.numel() > 0 else int(s.numel())
    limit = int(s.numel()) if max_rank is None else min(int(max_rank), int(s.numel()))
    r = max(1, min(r, limit))
    if snap_ranks:
        valid_snaps = sorted({int(v) for v in snap_ranks if int(v) >= r})
        if valid_snaps:
            snapped = valid_snaps[0]
            if snapped <= limit:
                r = snapped
            else:
                r = limit
    return max(1, r)


def classify_energy_severity(rho_r: float, *, warn_threshold: float = 0.85) -> str:
    """Classify squared Frobenius energy retention `rho_r` into PASS/INFO/WARN/RED."""
    val = float(rho_r)
    if val >= 0.95:
        return "PASS"
    if val >= float(warn_threshold):
        return "INFO"
    if val >= 0.70:
        return "WARN"
    return "RED"


def _streaming_frobenius_sq_scaled(
    x: torch.Tensor, scale: float, *, row_chunk: int = 1024
) -> float:
    """Accumulate exact FP64 squared Frobenius norm of `x / scale` without full-matrix FP64 copy."""
    if x.numel() == 0 or scale == 0.0:
        return 0.0
    s_f = float(scale)
    acc = 0.0
    n_rows = int(x.shape[0])
    for r0 in range(0, n_rows, row_chunk):
        blk = x[r0 : r0 + row_chunk].to(dtype=torch.float64) / s_f
        acc += float((blk * blk).sum().item())
    return acc


def _compute_erank_bounds(
    s_r_f64: torch.Tensor,
    e_tot_scaled: float,
    max_r: int,
) -> tuple[float, float]:
    """Return `(erank_top_r, erank_upper_bound)` using flat-tail energy residual (never mislabeled)."""
    s_pos = torch.clamp(s_r_f64, min=0.0)
    s_sum = float(s_pos.sum().item())
    if s_sum <= 0.0 or e_tot_scaled <= 0.0:
        return 0.0, 0.0
    p_top = s_pos / s_sum
    nz = p_top[p_top > 0.0]
    erank_top_r = math.exp(float(-(nz * torch.log(nz)).sum().item()))
    kept_e = float((s_pos * s_pos).sum().item())
    e_tail = max(0.0, e_tot_scaled - kept_e)
    rem = max(0, int(max_r) - int(s_pos.numel()))
    if e_tail <= 0.0 or rem <= 0:
        return erank_top_r, erank_top_r
    sigma_tail = math.sqrt(e_tail / float(rem))
    full_sum = s_sum + float(rem) * sigma_tail
    p_head = s_pos / full_sum
    nz_h = p_head[p_head > 0.0]
    ent = float(-(nz_h * torch.log(nz_h)).sum().item())
    p_t = sigma_tail / full_sum
    if p_t > 0.0:
        ent += -float(rem) * p_t * math.log(p_t)
    return erank_top_r, math.exp(ent)


def randomized_svd_lowrank(
    delta_w: torch.Tensor,
    rank: int,
    *,
    oversampling: int = 16,
    n_iter: int = 2,
    seed: int = 0,
    energy_threshold: float | None = None,
    snap_ranks: Sequence[int] | None = None,
    out_dtype: torch.dtype | None = None,
    warn_energy_threshold: float = 0.85,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Compute low-rank factors `(A, B)` such that `B @ A ~= delta_w` (`lora_alpha == r`).

    Shapes:
      - `delta_w`: `(out_features, in_features)`
      - `A`: `(r_eff, in_features)`
      - `B`: `(out_features, r_eff)`
    Always executes linear algebra in FP32 for BF16/FP16 stability.
    """
    if delta_w.ndim != 2:
        raise ValueError(
            f"randomized_svd_lowrank expects a 2D tensor, got shape {tuple(delta_w.shape)}"
        )
    if rank <= 0:
        raise ValueError(f"rank must be > 0, got {rank}")
    if oversampling < 0:
        raise ValueError(f"oversampling must be >= 0, got {oversampling}")
    if n_iter < 0:
        raise ValueError(f"n_iter must be >= 0, got {n_iter}")

    m, n = int(delta_w.shape[0]), int(delta_w.shape[1])
    max_r = min(m, n)
    r_req = min(int(rank), max_r)
    target_dtype = delta_w.dtype if out_dtype is None else out_dtype
    x_det = delta_w.detach()
    scale_raw = float(x_det.abs().max().item()) if x_det.numel() > 0 else 0.0
    if not math.isfinite(scale_raw):
        raise ValueError("randomized_svd_lowrank received non-finite input tensor.")
    use_f64 = (
        x_det.dtype == torch.float64
        or scale_raw == 0.0
        or scale_raw < 1e-12
        or scale_raw > 1e12
        or (m * n <= 1_048_576)
    )
    x_f64 = x_det.to(dtype=torch.float64) if use_f64 else x_det.to(dtype=torch.float32)
    scale = float(x_f64.abs().max().item()) if x_f64.numel() > 0 else 0.0
    if scale == 0.0:
        r_zero = r_req
        a_zero = torch.zeros((r_zero, n), dtype=target_dtype, device=delta_w.device)
        b_zero = torch.zeros((m, r_zero), dtype=target_dtype, device=delta_w.device)
        return (
            a_zero,
            b_zero,
            {
                "rank": r_zero,
                "energy_captured": 1.0,
                "rho_r": 1.0,
                "eps_r": 0.0,
                "sigma_1": 0.0,
                "stable_rank": 0.0,
                "erank_top_r": 0.0,
                "erank_upper_bound": 0.0,
                "severity": "PASS",
                "kept_energy": 0.0,
                "total_energy": 0.0,
                "fro_norm": 0.0,
                "fro_error": 0.0,
                "rel_fro_error": 0.0,
            },
        )

    # Streaming FP64 exact E_tot = ||dW||_F^2 scaled by max-abs prevents overflow/underflow.
    total_energy_scaled = _streaming_frobenius_sq_scaled(x_det, scale_raw)
    fro_norm_scaled = math.sqrt(max(0.0, total_energy_scaled))
    fro_norm = fro_norm_scaled * scale
    x_scaled = x_f64 / scale
    x = x_scaled.to(dtype=torch.float32) if use_f64 else x_scaled

    q_dim = min(max_r, r_req + int(oversampling))
    if q_dim >= max_r or (energy_threshold is not None and max_r <= 256):
        u_full, s_full, vh_full = torch.linalg.svd(x, full_matrices=False)
        u_sub, s_sub, vh_sub = u_full, s_full, vh_full
    else:
        gen = torch.Generator(device=x.device)
        gen.manual_seed(int(seed))
        omega = torch.randn((n, q_dim), dtype=torch.float32, device=x.device, generator=gen)
        y = x @ omega
        q_mat, _ = torch.linalg.qr(y, mode="reduced")
        for _ in range(int(n_iter)):
            z = x.T @ q_mat
            q_z, _ = torch.linalg.qr(z, mode="reduced")
            y = x @ q_z
            q_mat, _ = torch.linalg.qr(y, mode="reduced")
        b_proj = q_mat.T @ x
        u_hat, s_sub, vh_sub = torch.linalg.svd(b_proj, full_matrices=False)
        u_sub = q_mat @ u_hat

    if energy_threshold is not None:
        r_eff = choose_rank_for_energy(
            s_sub,
            float(energy_threshold),
            max_rank=r_req,
            snap_ranks=snap_ranks,
            total_energy=total_energy_scaled,
        )
    else:
        r_eff = r_req

    u_r = u_sub[:, :r_eff].to(dtype=torch.float64)
    s_r = s_sub[:r_eff].to(dtype=torch.float64)
    vh_r = vh_sub[:r_eff, :].to(dtype=torch.float64)
    sqrt_s = torch.sqrt(torch.clamp(s_r, min=0.0)) * math.sqrt(scale)
    b_f64 = u_r * sqrt_s.unsqueeze(0)
    a_f64 = sqrt_s.unsqueeze(1) * vh_r

    b_out = b_f64.to(dtype=target_dtype).contiguous()
    a_out = a_f64.to(dtype=target_dtype).contiguous()

    acc_dt = torch.float64 if use_f64 else torch.float32
    recon_scaled = (b_out.to(dtype=acc_dt) @ a_out.to(dtype=acc_dt)) / scale
    fro_err_scaled = float(torch.linalg.norm(x_scaled - recon_scaled, ord="fro").item())
    fro_err = fro_err_scaled * scale
    rel_err = fro_err_scaled / fro_norm_scaled if fro_norm_scaled > 0.0 else 0.0
    kept_e_scaled = float((s_r * s_r).sum().item())
    rho_r = min(1.0, max(0.0, kept_e_scaled / total_energy_scaled)) if total_energy_scaled > 0.0 else 1.0  # fmt: skip
    eps_r = math.sqrt(max(0.0, 1.0 - rho_r))
    s1_scaled = float(s_sub[0].to(dtype=torch.float64).item()) if s_sub.numel() > 0 else 0.0
    sigma_1 = s1_scaled * scale
    stable_rank = (total_energy_scaled / (s1_scaled * s1_scaled)) if s1_scaled > 0.0 else 0.0
    erank_top_r, erank_upper = _compute_erank_bounds(s_r, total_energy_scaled, max_r)
    energy_cap = rho_r
    scale_sq = scale * scale
    if math.isfinite(scale_sq) and scale_sq > 0.0:
        total_energy = total_energy_scaled * scale_sq
        kept_energy = kept_e_scaled * scale_sq
    elif scale > 1.0:
        total_energy = float("inf")
        kept_energy = float("inf") if kept_e_scaled > 0.0 else 0.0
    else:
        total_energy = 0.0
        kept_energy = 0.0

    stats: dict[str, Any] = {
        "rank": int(r_eff),
        "energy_captured": energy_cap,
        "rho_r": rho_r,
        "eps_r": eps_r,
        "sigma_1": sigma_1,
        "stable_rank": stable_rank,
        "erank_top_r": erank_top_r,
        "erank_upper_bound": erank_upper,
        "severity": classify_energy_severity(rho_r, warn_threshold=warn_energy_threshold),
        "kept_energy": kept_energy,
        "total_energy": total_energy,
        "fro_norm": fro_norm,
        "fro_error": fro_err,
        "rel_fro_error": rel_err,
    }
    return a_out, b_out, stats
