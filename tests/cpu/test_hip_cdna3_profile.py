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
"""Pure CPU tests for ROCm HIP RDNA3/4 (Wave32) vs CDNA3/CDNA2 (Wave64) backend profiles."""

from __future__ import annotations

import types

import pytest
import torch

from zipsr_adamw.kernels import backend


@pytest.mark.parametrize(
    ("arch", "family", "num_warps", "bpp", "bpp_mt"),
    [
        ("gfx1101:sramecc+:xnack-", "rdna34", 1, 8, 4),
        ("gfx942", "cdna3", 2, 4, 4),
        ("gfx90a", "cdna2", 2, 4, 4),
        ("gfx803", "hip_generic", 1, 4, 4),
    ],
)
def test_hip_family_profiles_wave32_vs_wave64(
    monkeypatch: pytest.MonkeyPatch,
    arch: str,
    family: str,
    num_warps: int,
    bpp: int,
    bpp_mt: int,
) -> None:
    saved_cache = dict(backend._BACKEND_PROFILE_CACHE)
    try:
        monkeypatch.setattr(torch.version, "hip", "6.4.43484", raising=False)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_properties",
            lambda _dev: types.SimpleNamespace(gcnArchName=arch),
        )
        backend._BACKEND_PROFILE_CACHE.clear()
        prof = backend.resolve_backend_profile("cuda:0")
        assert prof.family == family
        assert prof.num_warps == num_warps
        assert prof.num_stages == 1
        assert prof.blocks_per_program == bpp
        assert prof.blocks_per_program_mt == bpp_mt
        assert prof.waves_per_eu == 2
    finally:
        backend._BACKEND_PROFILE_CACHE.clear()
        backend._BACKEND_PROFILE_CACHE.update(saved_cache)
