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
"""Framework integration adapters for TorchTitan, Accelerate, and Hugging Face Trainer."""

from .accelerate import AccelerateZipSRBridge
from .hf_trainer import ZipSROptimizerFactory, make_zipsr_factory
from .muon import MuonWithZipSRAux, newton_schulz_5, split_muon_and_zipsr_param_groups
from .torchtitan import ZipSRTitanConfig, ZipSRTitanOptimizer

__all__ = [
    "AccelerateZipSRBridge",
    "MuonWithZipSRAux",
    "ZipSROptimizerFactory",
    "ZipSRTitanConfig",
    "ZipSRTitanOptimizer",
    "make_zipsr_factory",
    "newton_schulz_5",
    "split_muon_and_zipsr_param_groups",
]
