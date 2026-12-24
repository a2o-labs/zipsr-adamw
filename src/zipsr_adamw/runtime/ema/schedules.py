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
"""Pure decay, warmup, EDM2 power-function, and SWA weight schedules (zero DMA dependencies)."""

from __future__ import annotations

import math
from typing import Any, Literal

EMAMode = Literal["ema", "polyak_window", "swa", "edm2_power"]
DecaySchedule = Literal["fixed", "linear_warmup", "diffusers_power", "edm2_power"]
SWAWeightMode = Literal["uniform", "linear", "quadratic"]

EDM2_MAX_SIGMA_REL: float = 12.0**-0.5
_DEFAULT_UPDATE_EVERY: int = 10
_VALID_EMA_MODES: tuple[str, ...] = ("ema", "polyak_window", "swa", "edm2_power")
_VALID_DECAY_SCHEDULES: tuple[str, ...] = (
    "fixed",
    "linear_warmup",
    "diffusers_power",
    "edm2_power",
)
_VALID_SWA_WEIGHT_MODES: tuple[str, ...] = ("uniform", "linear", "quadratic")


def edm2_exp_to_std(gamma: float) -> float:
    """Clean-room Apache-2.0 utility: map EDM2 power exponent `gamma >= 0` to `sigma_rel`.

    Implements the CVPR 2024 power-function EMA relation
    `sigma_rel(gamma) = sqrt((gamma + 1) / ((gamma + 2)^2 * (gamma + 3)))` using pure `math`
    (zero `numpy` dependency, no code copied from `CC-BY-NC-SA-4.0` sources; utility only).
    """
    g = float(gamma)
    if not math.isfinite(g) or g < 0.0:
        raise ValueError(f"EDM2 gamma must be finite and >= 0.0, got {gamma!r}")
    return math.sqrt((g + 1.0) / (((g + 2.0) ** 2) * (g + 3.0)))


def edm2_std_to_exp(sigma_rel: float) -> float:
    """Clean-room Apache-2.0 utility: solve EDM2 cubic for exponent `gamma >= 0` from `sigma_rel`.

    Solves `x^3 + 7x^2 + (16 - c)x + (12 - c) = 0` (`c = sigma_rel**-2 >= 12.0`) on the unique
    non-negative root via safeguarded Newton-bisection in pure Python `math` (zero `numpy`
    dependency, `< 1e-13` accuracy; no code copied from `CC-BY-NC-SA-4.0` sources).
    """
    s = float(sigma_rel)
    if not math.isfinite(s) or s <= 0.0 or s > EDM2_MAX_SIGMA_REL * (1.0 + 1e-12):
        raise ValueError(
            f"EDM2 sigma_rel must be in (0.0, {EDM2_MAX_SIGMA_REL:.12f}] (12**-0.5), got {sigma_rel!r}"
        )
    s2 = s * s
    if s2 == 0.0:
        raise ValueError(f"EDM2 sigma_rel={sigma_rel!r} is too small (sigma_rel^2 underflowed).")
    c = 1.0 / s2
    if not math.isfinite(c):
        raise ValueError(f"EDM2 sigma_rel={sigma_rel!r} is too small (1/sigma_rel^2 overflowed).")
    if c <= 12.0:
        return 0.0

    def _f(x: float) -> float:
        return ((x + 7.0) * x + (16.0 - c)) * x + (12.0 - c)

    def _df(x: float) -> float:
        return (3.0 * x + 14.0) * x + (16.0 - c)

    lo = 0.0
    hi = max(1.0, math.sqrt(c))
    while _f(hi) < 0.0:
        next_hi = hi * 2.0
        if not math.isfinite(next_hi):
            raise ValueError(f"EDM2 bracket overflowed for sigma_rel={sigma_rel!r}")
        hi = next_hi
    x = 0.5 * (lo + hi)
    for _ in range(80):
        fx = _f(x)
        if fx < 0.0:
            lo = x
        else:
            hi = x
        if abs(fx) <= 1e-15 * max(1.0, c) and (hi - lo) <= 1e-15 * max(1.0, x):
            break
        dfx = _df(x)
        cand = x - fx / dfx if dfx > 0.0 else 0.5 * (lo + hi)
        x = cand if (lo < cand < hi) else 0.5 * (lo + hi)
    return x


def _validate_edm2_pair(
    *,
    sigma_rel: float | None,
    gamma: float | None,
    require_for_edm2: bool,
) -> tuple[float | None, float | None]:
    if sigma_rel is not None and gamma is not None:
        s = float(sigma_rel)
        g = float(gamma)
        g_from_s = edm2_std_to_exp(s)
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f"EDM2 gamma must be finite and > 0.0, got {gamma!r}")
        if not math.isclose(g_from_s, g, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"Inconsistent EDM2 sigma_rel={sigma_rel!r} (gamma={g_from_s:.8g}) and gamma={gamma!r}."
            )
        return s, g
    if sigma_rel is not None:
        s = float(sigma_rel)
        return s, edm2_std_to_exp(s)
    if gamma is not None:
        g = float(gamma)
        if not math.isfinite(g) or g <= 0.0:
            raise ValueError(f"EDM2 gamma must be finite and > 0.0, got {gamma!r}")
        return edm2_exp_to_std(g), g
    if require_for_edm2:
        s_def = 0.10
        return s_def, edm2_std_to_exp(s_def)
    return None, None


def _validate_hparams(
    *,
    mode: Any,
    decay: Any,
    update_every: Any,
    warmup_steps: Any,
    window_size: Any,
    staging_chunk_mb: int | None = None,
    sigma_rel: float | None = None,
    gamma: float | None = None,
    decay_schedule: Any = None,
    inv_gamma: float = 1.0,
    power: float = 0.75,
    min_decay: float = 0.0,
    update_after_step: int = 0,
    swa_weight_mode: Any = "uniform",
) -> tuple[
    EMAMode,
    float,
    int,
    int,
    int,
    DecaySchedule,
    float | None,
    float | None,
    float,
    float,
    float,
    int,
    SWAWeightMode,
]:
    if mode not in _VALID_EMA_MODES:
        raise ValueError(
            f"Unsupported HostPolyakEMA mode={mode!r}; expected one of {_VALID_EMA_MODES}."
        )
    dec_f = float(decay)
    if not (0.0 <= dec_f < 1.0):
        raise ValueError(f"decay must be in [0.0, 1.0), got {decay}")
    ue_i = int(update_every)
    if ue_i < 1:
        raise ValueError(f"update_every must be >= 1, got {update_every}")
    ws_i = int(warmup_steps)
    if ws_i < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    win_i = int(window_size)
    if win_i < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if staging_chunk_mb is not None and int(staging_chunk_mb) < 1:
        raise ValueError(f"staging_chunk_mb must be >= 1, got {staging_chunk_mb}")

    eff_sched = (
        ("edm2_power" if mode == "edm2_power" else "linear_warmup")
        if decay_schedule is None
        else str(decay_schedule)
    )
    if eff_sched not in _VALID_DECAY_SCHEDULES:
        raise ValueError(
            f"Unsupported decay_schedule={decay_schedule!r}; expected one of {_VALID_DECAY_SCHEDULES}."
        )
    inv_g_f = float(inv_gamma)
    if not math.isfinite(inv_g_f) or inv_g_f <= 0.0:
        raise ValueError(f"inv_gamma must be finite and > 0.0, got {inv_gamma!r}")
    pow_f = float(power)
    if not math.isfinite(pow_f) or pow_f <= 0.0:
        raise ValueError(f"power must be finite and > 0.0, got {power!r}")
    min_dec_f = float(min_decay)
    if not math.isfinite(min_dec_f) or not (0.0 <= min_dec_f < 1.0):
        raise ValueError(f"min_decay must be in [0.0, 1.0), got {min_decay!r}")
    if min_dec_f > dec_f:
        raise ValueError(f"min_decay ({min_dec_f}) must be <= decay ({dec_f}).")
    ua_i = int(update_after_step)
    if ua_i < 0:
        raise ValueError(f"update_after_step must be >= 0, got {update_after_step!r}")
    swa_wm_s = str(swa_weight_mode)
    if swa_wm_s not in _VALID_SWA_WEIGHT_MODES:
        raise ValueError(
            f"Unsupported swa_weight_mode={swa_weight_mode!r}; expected one of {_VALID_SWA_WEIGHT_MODES}."
        )
    need_edm2 = mode == "edm2_power" or eff_sched == "edm2_power"
    s_rel_v, gamma_v = _validate_edm2_pair(
        sigma_rel=sigma_rel, gamma=gamma, require_for_edm2=need_edm2
    )
    return (
        mode,
        dec_f,
        ue_i,
        ws_i,
        win_i,
        eff_sched,  # type: ignore[return-value]
        s_rel_v,
        gamma_v,
        inv_g_f,
        pow_f,
        min_dec_f,
        ua_i,
        swa_wm_s,
    )


def effective_ema_decay(
    *,
    mode: EMAMode,
    decay_schedule: DecaySchedule,
    decay: float,
    min_decay: float,
    warmup_steps: int,
    update_every: int,
    update_after_step: int,
    inv_gamma: float,
    power: float,
    gamma: float | None,
    update_idx: int,
    step_count: int,
) -> float:
    """Compute effective scalar EMA decay for `update_idx` / `step_count`."""
    if step_count <= update_after_step:
        return 0.0
    if mode == "edm2_power" or decay_schedule == "edm2_power":
        assert gamma is not None
        t_next = float(max(1, step_count - update_after_step))
        t_delta = float(min(update_every, max(1, step_count - update_after_step)))
        return max(0.0, min(1.0, (1.0 - t_delta / t_next) ** (gamma + 1.0)))
    if decay_schedule == "diffusers_power":
        s_eff = float(max(0, step_count - update_after_step - 1))
        val = 1.0 - (1.0 + s_eff / inv_gamma) ** (-power)
        return max(min_decay, min(decay, val))
    if decay_schedule == "fixed":
        return decay
    if warmup_steps > 0 and update_idx <= warmup_steps:
        return min(decay, (1.0 + float(update_idx)) / (10.0 + float(update_idx)))
    return decay


def swa_effective_weight(
    swa_weight_mode: SWAWeightMode, update_idx: int, sample_weight: float | None
) -> float:
    """Compute per-update SWA weight for uniform, linear, quadratic, or explicit weighting."""
    if sample_weight is not None:
        return float(sample_weight)
    if swa_weight_mode == "linear":
        return float(update_idx)
    if swa_weight_mode == "quadratic":
        return float(update_idx * update_idx)
    return 1.0


__all__ = [
    "EDM2_MAX_SIGMA_REL",
    "DecaySchedule",
    "EMAMode",
    "SWAWeightMode",
    "_DEFAULT_UPDATE_EVERY",
    "_VALID_DECAY_SCHEDULES",
    "_VALID_EMA_MODES",
    "_VALID_SWA_WEIGHT_MODES",
    "_validate_edm2_pair",
    "_validate_hparams",
    "edm2_exp_to_std",
    "edm2_std_to_exp",
    "effective_ema_decay",
    "swa_effective_weight",
]
