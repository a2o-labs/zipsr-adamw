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
"""Optional-dependency HF Trainer / TRL / Axolotl / LLaMA-Factory tail-switch callback."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:

    class _BaseTrainerCallback:
        pass
else:
    try:
        from transformers import TrainerCallback as _BaseTrainerCallback
    except ImportError:

        class _BaseTrainerCallback:
            """Fallback base when `transformers` is not installed."""


_ALLOWED_TARGET_MODES: tuple[str, ...] = ("bf16_sr_noeco", "bf16_int8_kahan")


def _validate_opt_bound(name: str, val: float | None, *, allow_zero: bool, allow_one: bool) -> float | None:  # fmt: skip
    if val is None:
        return None
    if isinstance(val, bool):
        raise TypeError(f"{name} must be a finite float or None, got bool {val!r}.")
    f_val = float(val)
    lo_ok = f_val >= 0.0 if allow_zero else f_val > 0.0
    hi_ok = f_val <= 1.0 if allow_one else f_val < 1.0
    if not (math.isfinite(f_val) and lo_ok and hi_ok):
        lo_br = "[" if allow_zero else "("
        hi_br = "]" if allow_one else ")"
        raise ValueError(f"{name} must be finite in {lo_br}0.0, 1.0{hi_br}, got {val!r}.")
    return f_val


def _unwrap_zipsr_optimizer(optimizer: Any) -> Any | None:
    """Walk Accelerate / FSDP / offload wrappers (cycle-safe) to find switchable ZipSR optimizer."""
    cur = optimizer
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if callable(getattr(cur, "switch_mode", None)) and hasattr(cur, "mode"):
            return cur
        nxt = None
        for attr in ("optimizer", "base_optimizer", "basic_optimizer"):
            cand = getattr(cur, attr, None)
            if cand is not None and cand is not cur:
                nxt = cand
                break
        cur = nxt
    return None


def _read_current_lr(lr_scheduler: Any, optimizer: Any) -> float | None:
    raw: Any = None
    if lr_scheduler is not None and callable(getattr(lr_scheduler, "get_last_lr", None)):
        try:
            lrs = lr_scheduler.get_last_lr()
        except AttributeError:
            lrs = None
        if lrs:
            raw = lrs[0]
    if raw is None and optimizer is not None:
        pgs = getattr(optimizer, "param_groups", None)
        if pgs:
            raw = pgs[0].get("lr")
    if raw is None or isinstance(raw, bool):
        return None
    f_val = float(raw.item()) if callable(getattr(raw, "item", None)) else float(raw)
    return f_val if (math.isfinite(f_val) and f_val >= 0.0) else None


class ZipSRTailSwitchCallback(_BaseTrainerCallback):
    """Idempotent WSD cooldown mode-switcher & optional `HostPolyakEMA` tail driver.

    `switch_at_fraction` and `switch_at_lr_ratio` combine via logical `OR` semantics:
    the first trigger satisfied after warmup switches `opt.mode` once. `_peak_lr` is
    tracked purely in memory (not serialized into trainer checkpoints).
    """

    def __init__(
        self,
        target_mode: str = "bf16_int8_kahan",
        *,
        switch_at_fraction: float | None = 0.85,
        switch_at_lr_ratio: float | None = None,
        ema: Any | None = None,
        ema_start_fraction: float | None = None,
    ) -> None:
        if target_mode not in _ALLOWED_TARGET_MODES:
            raise ValueError(f"target_mode must be one of {_ALLOWED_TARGET_MODES}, got {target_mode!r}.")  # fmt: skip
        self.target_mode = target_mode
        self.switch_at_fraction = _validate_opt_bound("switch_at_fraction", switch_at_fraction, allow_zero=False, allow_one=True)  # fmt: skip
        self.switch_at_lr_ratio = _validate_opt_bound("switch_at_lr_ratio", switch_at_lr_ratio, allow_zero=False, allow_one=False)  # fmt: skip
        self.ema = ema
        self.ema_start_fraction = _validate_opt_bound("ema_start_fraction", ema_start_fraction, allow_zero=True, allow_one=True)  # fmt: skip
        self._peak_lr: float = 0.0
        self._switched: bool = False
        self.last_switch_report: dict[str, Any] | None = None

    def on_step_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        optimizer: Any = None,
        lr_scheduler: Any = None,
        **kwargs: Any,
    ) -> Any:
        del args, kwargs
        step = int(getattr(state, "global_step", 0) or 0)
        max_steps = int(getattr(state, "max_steps", 0) or 0)
        progress = min(max(step / max_steps, 0.0), 1.0) if max_steps > 0 else None
        opt = _unwrap_zipsr_optimizer(optimizer)
        cur_lr = _read_current_lr(lr_scheduler, opt if opt is not None else optimizer)
        if cur_lr is not None and cur_lr > self._peak_lr:
            self._peak_lr = cur_lr

        if opt is not None and not self._switched:
            if opt.mode == self.target_mode:
                self._switched = True
            else:
                by_frac = self.switch_at_fraction is not None and progress is not None and progress >= self.switch_at_fraction  # fmt: skip
                by_lr = self.switch_at_lr_ratio is not None and cur_lr is not None and self._peak_lr > 0.0 and cur_lr < self._peak_lr and cur_lr <= self._peak_lr * self.switch_at_lr_ratio  # fmt: skip
                if by_frac or by_lr:
                    self.last_switch_report = opt.switch_mode(self.target_mode)
                    self._switched = True

        if self.ema is not None and step >= 1:
            in_window = self.ema_start_fraction is None or (progress is not None and progress >= self.ema_start_fraction)  # fmt: skip
            lr_max = self._peak_lr if self._peak_lr > 0.0 else None
            swa_mode = getattr(self.ema, "swa_weight_mode", None)
            needs_progress = swa_mode in ("tail_uniform", "poly_suffix", "inv_lr")
            needs_lr = swa_mode == "inv_lr"
            progress_ok = (not needs_progress) or (progress is not None)
            lr_ok = (not needs_lr) or (cur_lr is not None and lr_max is not None)
            if in_window and progress_ok and lr_ok:
                self.ema.update(step=step, progress=progress, lr=cur_lr, lr_max=lr_max)
        return control


__all__ = ["ZipSRTailSwitchCallback"]
