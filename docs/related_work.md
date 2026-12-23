# Related Work & Positioning

## Optimizer Compression: `ReAdam` (`arXiv:2612.29311`)

*ReAdam* (Prabhu et al., `arXiv:2612.29311`, MIT) compresses **optimizer state only** via coordinate-wise gradient scaling (Adafactor rank-1 FP32 row/column scales), 8-bit dynamic fallback for 1D tensors, and blockless 4-bit hybrid log-linear normalized state (`~0.50 B/p` state), while **retaining FP32/AMP master weights** with RTN casts (`~4.50–6.50 B/p` total) and applying Philox-4x32-10 stochastic rounding solely to the 4-bit state.

By contrast, **ZipSR-AdamW** eliminates the FP32 master copy completely (`3.0625 B/p` total in `bf16_sr_noeco`, `4.0625 B/p` in `bf16_int8_kahan`), applying unbiased Philox-4x32 stochastic rounding directly to BF16 weights alongside Triton v3 CUDA/ROCm kernels, single-pass FP8/MXFP8 epilogues, FSDP2/HSDP/DCP support, and measured MoE/RLVR training.

## Sparse RL Weight Synchronization

- **`SparseRL-Sync` (`arXiv:2605.07330v1`)**: Leverages `>= 99%` BF16 step sparsity in RL post-training via external post-optimizer hooks comparing FP32 master weights against previous BF16 weights.
- **`veRL` `delta_sharded` / SkyRL Delta Sync**: Computes diffs against an external `W_old` snapshot buffer.
- **`ULPack` (`arXiv:2610.14184v2`)**: Reference-conditioned lossless codec for stored checkpoint trajectories (`29.8%` smaller than baseline).
- **ZipSR-AdamW (`EPILOGUE_DIRTY_XOR_DELTA = 4`)**: Emits sparse overwrite/XOR deltas **in-register during a single fused masterless Triton step** (`Single` and `MultiTensor` shells), requiring `0 B/p` `W_old` snapshot memory and `0` extra HBM weight reads.

## WSD Annealing & Low-Precision Tail Stability (`v0.3.0` Research Notes)

- Decay phase (`10%–20%` of steps) with `1 - sqrt` or linear cooling suppresses transverse oscillations (`MiniCPM`, `arXiv:2404.06395`; `Hägele et al.`, `arXiv:2405.18392`; `River Valley WSD`, `arXiv:2410.05192`; `WSM`, `arXiv:2507.17634`).
- Precision lift during decay (`NVFP4 Pretraining`, `arXiv:2509.25149`; `Nubank ZIP-SR`, `arXiv:2610.12444` enabling `m_nf4_sr=True` on `lm_head` for the final `10%`) and `row_v_int8_m` / `emb_state_fp32=True` paired with `HostPolyakEMA` address embedding signal swamping (`LPMM`, `arXiv:2309.01507`; `SOLO`, `arXiv:2505.00347`; `BReD`, `arXiv:2611.33951`).

## Ecosystem Plugins

- **`ologan-sleek>=0.2.1`** (`@OloganAI`, `BSD-3-Clause`, `https://github.com/ologan/sleek`): PTX clean-room backend primitives. Note: PyPI `sleek==0.0.1` is an unrelated placeholder package and must never be installed.
