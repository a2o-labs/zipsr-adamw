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
"""Framework integration adapters for TorchTitan, Accelerate, HF Trainer, TRL, verl, Axolotl, and LLaMA-Factory."""

from .accelerate import AccelerateZipSRBridge
from .axolotl import ZipSRAxolotlPlugin
from .hf_trainer import (
    ZipSROptimizerFactory,
    ZipSRTrainerMixin,
    compute_chunked_ce_loss,
    make_zipsr_factory,
    resolve_base_and_lm_head,
)
from .llamafactory import (
    build_llamafactory_zipsr_optimizer,
    patch_llamafactory_custom_trainer,
)
from .muon import MuonWithZipSRAux, newton_schulz_5, split_muon_and_zipsr_param_groups
from .torchtitan import ZipSRTitanConfig, ZipSRTitanOptimizer
from .trl import ZipSRTRLConfig, make_zipsr_grpo_trainer_cls, make_zipsr_sft_trainer_cls
from .verl import (
    ZipSRVerlAdamW,
    build_verl_tier0_config,
    tag_verl_model_for_zipsr,
    verl_chunked_logps_entropy,
)

__all__ = [
    "AccelerateZipSRBridge",
    "MuonWithZipSRAux",
    "ZipSRAxolotlPlugin",
    "ZipSROptimizerFactory",
    "ZipSRTRLConfig",
    "ZipSRTitanConfig",
    "ZipSRTitanOptimizer",
    "ZipSRTrainerMixin",
    "ZipSRVerlAdamW",
    "build_llamafactory_zipsr_optimizer",
    "build_verl_tier0_config",
    "compute_chunked_ce_loss",
    "make_zipsr_factory",
    "make_zipsr_grpo_trainer_cls",
    "make_zipsr_sft_trainer_cls",
    "newton_schulz_5",
    "patch_llamafactory_custom_trainer",
    "resolve_base_and_lm_head",
    "split_muon_and_zipsr_param_groups",
    "tag_verl_model_for_zipsr",
    "verl_chunked_logps_entropy",
]
