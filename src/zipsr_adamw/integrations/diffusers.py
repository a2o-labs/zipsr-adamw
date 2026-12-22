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
"""Zero-dep `diffusers` integration with `0 B` GPU VRAM `DiffusersHostEMAAdapter`."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from .._dtensor import unwrap_local
from ..ema import HostPolyakEMA
from ..runtime.builder import ZipSRBundle
from ..runtime.presets import build_zipsr_preset
from .accelerate import AccelerateZipSRBridge


class DiffusersHostEMAAdapter:
    """Duck-types `diffusers.training_utils.EMAModel` backed by `0 B` GPU VRAM `HostPolyakEMA`."""

    def __init__(self, ema: HostPolyakEMA) -> None:
        self._ema = ema
        self._stored_params: list[torch.Tensor] | None = None
        self._stored_targets: list[torch.Tensor] | None = None

    @property
    def optimization_step(self) -> int:
        return int(self._ema.call_count)

    @property
    def ema(self) -> HostPolyakEMA:
        return self._ema

    def step(self, parameters: Iterable[torch.Tensor] | None = None) -> bool:
        """Advance host FP32 EMA shadow (matches `EMAModel.step(parameters)` signature)."""
        _ = parameters
        return self._ema.update()

    def store(self, parameters: Iterable[torch.Tensor] | None = None) -> None:
        """Snapshot live parameters onto CPU (`0 B` GPU VRAM) prior to `copy_to()`."""
        self._ema.wait()
        targets = (
            list(parameters) if parameters is not None else list(self._ema._params_by_name.values())
        )
        self._stored_targets = targets
        self._stored_params = [unwrap_local(p).detach().to(device="cpu").clone() for p in targets]

    def copy_to(self, parameters: Iterable[torch.Tensor] | None = None) -> None:
        """Copy host FP32 shadow weights into `parameters` (or tracked model parameters)."""
        self._ema.wait()
        if parameters is None:
            self._ema.copy_to_model()
            return
        targets = list(parameters)
        shadows = list(self._ema._shadows.values())
        if len(targets) != len(shadows):
            raise ValueError(
                f"DiffusersHostEMAAdapter.copy_to() length mismatch: "
                f"got {len(targets)} params, expected {len(shadows)}."
            )
        with torch.no_grad():
            if getattr(self._ema, "restore_row_rms", False) and hasattr(
                self._ema, "_restore_row_rms_into"
            ):
                for dst, sh in zip(targets, shadows, strict=True):
                    self._ema._restore_row_rms_into(dst, sh)
            elif getattr(self._ema, "restore_row_rms", False):
                for dst, sh in zip(targets, shadows, strict=True):
                    d_loc = unwrap_local(dst)
                    sh_dev = sh.to(device=d_loc.device, dtype=torch.float32)
                    if d_loc.ndim >= 2:
                        orig_rms = (
                            d_loc.detach()
                            .to(torch.float32)
                            .pow(2)
                            .mean(dim=-1, keepdim=True)
                            .sqrt()
                        )
                        sh_rms = sh_dev.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
                        sh_dev = sh_dev * (orig_rms / sh_rms)
                    d_loc.copy_(sh_dev.to(dtype=d_loc.dtype))
            else:
                for dst, sh in zip(targets, shadows, strict=True):
                    unwrap_local(dst).copy_(sh)

    def restore(self, parameters: Iterable[torch.Tensor] | None = None) -> None:
        """Restore weights previously captured by `store()`."""
        if self._stored_params is None:
            raise RuntimeError("DiffusersHostEMAAdapter.restore() called before store().")
        targets = (
            list(parameters)
            if parameters is not None
            else (self._stored_targets or list(self._ema._params_by_name.values()))
        )
        if len(targets) != len(self._stored_params):
            raise ValueError(
                f"DiffusersHostEMAAdapter.restore() length mismatch: "
                f"got {len(targets)} params, expected {len(self._stored_params)}."
            )
        with torch.no_grad():
            for dst, saved in zip(targets, self._stored_params, strict=True):
                unwrap_local(dst).copy_(saved)
        self._stored_params = None
        self._stored_targets = None

    def state_dict(self) -> dict[str, Any]:
        return self._ema.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._ema.load_state_dict(state_dict)

    def report_memory_bytes(self) -> dict[str, int]:
        return self._ema.report_memory_bytes()

    def close(self) -> None:
        self._stored_params = None
        self._stored_targets = None
        self._ema.close()


@dataclass
class DiffusersZipSRBundle:
    """Bundle returned by `build_diffusers_zipsr_bundle`."""

    bundle: ZipSRBundle
    optimizer: Any
    controller: Any
    ema: DiffusersHostEMAAdapter | None
    bridge: AccelerateZipSRBridge | None


def build_diffusers_zipsr_bundle(
    transformer: nn.Module,
    *,
    lr: float = 1e-4,
    mode: str = "bf16_int8_kahan",
    ema_mode: str | None = "edm2_power",
    sigma_rel: float = 0.10,
    decay: float = 0.999,
    update_every: int = 10,
    frozen_modules: Sequence[nn.Module] = (),
    accelerator: Any | None = None,
    max_grad_norm: float | None = 1.0,
    **kwargs: Any,
) -> DiffusersZipSRBundle:
    """Build a `diffusion_flow` ZipSR bundle for DiT / Flux / Wan / SD3 training.

    Verifies that every module in `frozen_modules` (e.g., `vae`, `text_encoder`) has
    `requires_grad=False` on all parameters so zero optimizer/EMA bytes are allocated for them.
    """
    for fmod in frozen_modules:
        for name, p in fmod.named_parameters():
            if p.requires_grad:
                raise ValueError(
                    f"frozen_modules contains trainable parameter {name!r} "
                    f"in {fmod.__class__.__name__}; call module.requires_grad_(False) first."
                )

    ema_kwargs: dict[str, Any] | None = None
    enable_ema = ema_mode is not None
    if enable_ema:
        ema_kwargs = {"mode": ema_mode, "update_every": int(update_every)}
        if ema_mode == "edm2_power":
            ema_kwargs["sigma_rel"] = float(sigma_rel)
        else:
            ema_kwargs["decay"] = float(decay)
    extra_ema = kwargs.pop("ema_kwargs", None)
    if isinstance(extra_ema, dict) and ema_kwargs is not None:
        ema_kwargs.update(extra_ema)

    bundle = build_zipsr_preset(
        transformer,
        "diffusion_flow",
        lr=float(lr),
        mode=mode,
        enable_ema=enable_ema,
        ema_kwargs=ema_kwargs,
        **kwargs,
    )
    ema_adapter = DiffusersHostEMAAdapter(bundle.ema) if bundle.ema is not None else None
    bridge = (
        AccelerateZipSRBridge(
            accelerator,
            transformer,
            bundle.optimizer,
            bundle.controller,
            max_grad_norm=max_grad_norm,
        )
        if accelerator is not None
        else None
    )
    return DiffusersZipSRBundle(
        bundle=bundle,
        optimizer=bundle.optimizer,
        controller=bundle.controller,
        ema=ema_adapter,
        bridge=bridge,
    )


__all__ = [
    "DiffusersHostEMAAdapter",
    "DiffusersZipSRBundle",
    "build_diffusers_zipsr_bundle",
]
