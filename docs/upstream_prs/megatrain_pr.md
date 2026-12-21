# PR Draft: Add Optional `optimizer_type: "zipsr_host"` (`3.0625 B/p` vs `12.0 B/p` Host RAM) for MegaTrain

- **Status**: Draft PR package (for human review BEFORE opening on `DLYuanGod/MegaTrain`)
- **Upstream Target**: `DLYuanGod/MegaTrain` (`infinity/optimizer.py`, `infinity/model/cpu_master.py`, `examples/sft/train.py`)
- **Reference Package**: `a2o-labs/zipsr-adamw` (Apache-2.0, `zipsr-adamw==0.2.0`)

## Summary

MegaTrain solves single-GPU VRAM exhaustion by streaming layers from CPU DRAM while running optimizer updates on host memory. Its default optimizer path keeps an FP32 master copy plus FP32 `m`/`v` AdamW states on CPU (`12.0 B/p` total), which hits host-RAM OOM around `~14.2B` parameters on a `176 GB` host RAM node (`170 GB` usable after `6 GB` pinned-slab headroom).

`zipsr-adamw` is an **orthogonal memory-hierarchy upgrade** for MegaTrain's host pool:

| Host Pool Format | Bytes / Trunk Param | `176 GB` Host RAM (`6 GB` headroom, `2%` FP32 Emb) | Max Model Size |
|---|---:|---:|---:|
| MegaTrain FP32 CPU Master + AdamW | `12.0000 B/p` (`4.0` w + `4.0` `m` + `4.0` `v`) | `14B` (`168.0 GB`) fits tightly; `14.5B` (`174.0 GB`) OOM | **`14.17B`** |
| ZipSR Masterless BF16 + 4-bit NF4/Dyn4 | **`3.0625 B/p`** (`2.0` w + `1.0625` state, `3.92x` smaller on trunk) | `50B` (`162.1 GB`) fits cleanly (`3.70x` incl. `2%` FP32 `Emb32`) | **`52.45B`** |

*Analytical figures above use decimal GB (`1e9` bytes / B-param) via `estimate_megatrain_vs_zipsr_host_ram()`. Live G4 Blackwell SM120 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `97,887 MiB` VRAM, `176.88 GiB` `MemTotal`, `170.84 GiB` `MemAvailable`, `0.0 GiB` swap) measured host-RAM sweep (`GiB`):*

| Model Size | MegaTrain FP32 Host RSS (`GiB`) | ZipSR Host RSS (`GiB`) | ZipSR GPU Stream Slice (`GiB`) |
|---|---:|---:|---:|
| `7B` | `81.26` | `21.19` | `0.22` |
| `12B` | `137.14` | — | — |
| `14B` | `159.49` | `41.16` | `0.22` |
| `15B` | `SIGKILL OOM (-9, expected 167.64 vs MemAvail 170.84)` | — | — |
| `24B` | `OOM` | `69.68` | `0.22` |
| `32B` | `OOM` | `92.50` | `0.22` |
| `50B` | `OOM` | **`143.84`** | **`0.22`** |

## Proposed Upstream Seams (Zero Hard Dependency)

1. **`infinity/optimizer.py` (`ParameterState` / optimizer builder)**:
   - Add optional `optimizer_type: "zipsr_host"` branch lazily importing `zipsr_adamw.integrations.megatrain.attach_zipsr_to_megatrain` (raising a clear `ImportError("pip install zipsr-adamw")` only when selected).
   - Preserves `Emb32` / `LN32` / Cautious-exempt tensors in FP32 while demoting eligible 2D trunk master weights (`numel >= 4096`, `numel % 128 == 0`) to `4096`-byte aligned masterless BF16 slabs (`2.0 B/p`) paired with block-128 NF4/Dyn4 4-bit states (`1.0625 B/p`).
2. **`infinity/model/cpu_master.py` (`CPUMasterModel`)**:
   - Reuses existing `CPUMasterModel.get_parameters()` (falling back to `.parameters()`), `cpu_layers` FQN discovery, and `_sync_params_to_gpu()`.
   - When `sync_on_step=True`, `ZipSRHostOptimizer.step()` automatically invokes `cpu_master._sync_params_to_gpu()` right after updating host slabs so streamed GPU layers receive updated BF16 weights on the next microstep.
   - `ZipSRHostOptimizer` preserves the `lr == 0.0 and weight_decay == 0.0` `NaN` no-op guard and standard `state_dict()` / `load_state_dict()` parity.
3. **`examples/sft/train.py`**:
   - Add CLI/config switch `--optimizer-type zipsr_host` wiring `attach_zipsr_to_megatrain(cpu_master, lr=..., weight_decay=..., betas=..., eps=...)`.
   - Log `opt.report_host_memory_bytes()` once after step 1 (`host_weight_bytes`, `host_state_bytes`, `host_total_bytes`, `total_host_bpp`, `fp32_adamw_equiv_bytes`, `host_compression_ratio`, `demoted_bf16_params`, `retained_fp32_params`).

## Minimal Integration Snippet

```python
from zipsr_adamw.integrations.megatrain import attach_zipsr_to_megatrain

# Drop-in replacement for DeepSpeedCPUAdam / torch.optim.AdamW on CPUMasterModel
optimizer = attach_zipsr_to_megatrain(
    cpu_master,
    lr=1e-4,
    weight_decay=0.1,
    betas=(0.9, 0.95),
    eps=1e-8,
    sync_on_step=True,
    pin_memory=True,
)
# optimizer.step() updates 4KB-aligned BF16 + 4-bit host slabs and invokes
# cpu_master._sync_params_to_gpu() automatically.
print(optimizer.report_host_memory_bytes())
```

## Standalone Alternative (`LayerPagedZipSR`)

For training loops that do not use `CPUMasterModel`, `zipsr_adamw.distributed.layer_pager.LayerPagedZipSR(model, ...)` provides an equivalent plug-and-play layer-streaming wrapper with:
- Auto-discovery of `.layers`, `.model.layers`, or `.transformer.h` (or explicit `layers=[...]`).
- Deferred optimizer steps only (`post_accumulate_grad_hook` -> `step()`; `torch.autograd.grad(y.sum(), x)` never mutates weights or step counters).
- Full `torch.utils.checkpoint(..., use_reentrant=False | True)` and `torch.no_grad()` eval safety.
- Full `state_dict()` / `load_state_dict()` (`assign=True` rejected fail-closed), `zero_grad()`, `detach_layer_hooks()`, and fail-closed `DistributedDataParallel` rejection.

## Guardrails & Non-Goals

- **`NEG-MM-01`**: Zero 4-bit Muon momentum; this integration applies strictly to AdamW (`ZipSRAdamW`).
- **Live G4 `50B+` validation**: Verified on `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`176.88 GiB` `MemTotal`, `170.84 GiB` `MemAvailable`): FP32 master hit `SIGKILL OOM (rc=-9)` at `15B`, while `ZipSR` completed `50B` cleanly at `143.84 GiB` host RSS and `0.22 GiB` GPU stream slice (`layer_paged_zipsr`: `loss 7.09375 -> 0.14515`, `3.0625 B/p`, `3.918x`; `megatrain_host_opt`: `loss 0.65763 -> 0.19736`, `3.0698 B/p`, `3.909x`).
- **Platform notes**: On AMD ROCm, avoid installing `zipsr-adamw[triton]` (use the Triton wheel bundled with ROCm PyTorch). On Intel XPU, install `triton-xpu` from the PyTorch `/whl/xpu` index.

## Testing & Verification Checklist

- [x] `zipsr-adamw` CPU suite (`tests/cpu/test_m26_layer_paged_megatrain.py`) verifies analytical `14B` vs `50B+` RAM crossover, `LayerPagedZipSR` convergence/checkpointing/eval/lifecycle/DDP guard, `ZipSRHostOptimizer` duck-typed `CPUMasterModel` sync/demotion/`NaN` guard/round-trip, and zero eager `infinity`/`megatrain` imports.
- [x] `tests/cpu/test_ast_zero_coupling.py` forbids top-level eager `infinity` / `megatrain` imports.
- [x] Live G4 Blackwell SM120 `50B` host-RAM sweep recorded (`7B`: `81.26` vs `21.19 GiB`; `12B`: `137.14 GiB` FP32; `14B`: `159.49` vs `41.16 GiB`; `15B`: `SIGKILL OOM (-9, MemAvail 170.84 GiB)`; `24B`: `69.68 GiB`; `32B`: `92.50 GiB`; `50B`: `143.84 GiB`; GPU stream slice `0.22 GiB`).
- [ ] Run end-to-end `DLYuanGod/MegaTrain` SFT CLI smoke with `--optimizer-type zipsr_host` before merging upstream.
