# ZipSR-AdamW `v0.2.8.post1` Release Notes

**Release Date**: 2026-12-23  
**License**: Apache-2.0 (`torch>=2.4` core dependency, zero `numpy`, zero C extensions)  
**Public API**: `14` curated top-level exports in `__all__` (`zipsr_adamw.__version__ == "0.2.8.post1"`)  
**Defaults (unchanged)**: `m_codebook="nf4"`, `DEFAULT_PHILOX_ROUNDS=7`, `num_warps=1`, `optim.py` untouched  
**Upstream Audit Baseline**: `vllm-project/vllm v0.35.0` (`2026-12-08`) and `sgl-project/sglang v1.0.1` (`2026-12-22`)

`v0.2.8.post1` is a targeted compatibility patch fixing **3 `BREAKING`** issues and **3 `DRIFT`** gaps found by source-level audit against `vllm v0.35.0` and `sglang v1.0.1`, plus adding the `Programming Language :: Python :: 3.14` classifier.

---

## Fixes (`3 BREAKING` + `3 DRIFT`)

1. **`BREAKING #1` — SGLang flattened bucket serialization & per-rank payloads (`runtime/tensor_bucket.py`)**:
   - `pack_flattened_bucket_payloads` now calls `sg_serializer_cls.serialize(data, output_str=True)` on the `{"flattened_tensor", "metadata"}` dict (matching SGLang `weight_updater.py:519-520`) instead of serializing the bucket instance.
   - Added backward-compatible `num_ranks: int = 1` and `per_rank_list: bool = False` (rejects `num_ranks < 1`) so SGLang `#48657` (`tp_size * pp_size`) receives independent per-rank serialized payloads.
2. **`BREAKING #2` — SGLang pure-tensor sparse delta encoding (`runtime/delta_sync.py`)**:
   - Exported `SGLANG_SPARSE_IDX_SUFFIX = "__zipsr_idx"`, `SGLANG_SPARSE_VAL_XOR_SUFFIX = "__zipsr_val_xor"`, `SGLANG_SPARSE_VAL_OW_SUFFIX = "__zipsr_val_ow"`, and `encode_sglang_sparse_named_tensors(...)` emitting plain `(name, torch.Tensor)` pairs that pass SGLang's `_unwrap_tensor` / `.to(device)` pre-hook cleanly.
   - Upgraded `sglang_zipsr_sparse_weight_loader` pre-validation to pair suffix tensors (`uint16` or `bfloat16` values) and fail closed before mutating any weights on orphan suffixes, duplicates, `xor`/`ow` conflicts, missing params, or invalid dtype/shape. Preserves full compatibility with `SparseTensorDelta`, 2/3-tuples, and dense tensors.
3. **`BREAKING #3` — `ZipSRWeightSync` SGLang `v1.0.x` & vLLM `v0.35.0` transport updates (`runtime/rlvr_sync.py`)**:
   - **SGLang `colocate_ipc`**: Detects both `named_tensors` (with explicit `load_format`) and legacy `serialized_named_tensors`; reads `server_args.{tp_size,pp_size}` to build per-rank payload lists; wraps `push_weights()` in `begin_weight_update()` / `try ... finally: end_weight_update()`.
   - **vLLM & SGLang `nccl_bucketed`**: Never assumes metadata-only `StatelessProcessGroup` exposes `.broadcast()`; lazily wraps with `PyNcclCommunicator` when available. vLLM prefers `init_weight_transfer_engine` / `start_weight_update` / `update_weights` / `finish_weight_update` duck protocol with legacy `collective_rpc` fallback. SGLang fails closed if no broadcast-capable communicator is available and overlaps rank-0 broadcast with `update_weights_from_distributed` on a background thread.
4. **`DRIFT #1` — `check_sparse_plannable` guards (`runtime/delta_sync.py`)**:
   - Added `"AITER"`, `"EPLB"`, and `"ONLINE_QUANT"` to `_BLOCKED_BACKEND_SUBSTRS`.
   - Added `use_load_plan: bool = True` and `model: Any | None = None` (forwarded through `VersionedDeltaRing.plan_sync`, `build_vllm_sparse_patch_payload`, and `apply_vllm_sparse_patch`), blocking MoE updates when `use_load_plan=False` (`vllm#76519` / `verl#9357` / `NVIDIA-NeMo/RL#5846`), checking `model.enable_eplb` / `model.quantizes_on_load`, and lazily delegating to `vllm.model_executor.model_loader.reload.plan.check_sparse_plannable(model)` when importable.
5. **`DRIFT #2` — vLLM `SparseWeightPatch` alignment (`runtime/delta_sync.py`)**:
   - Added frozen dataclass `ZipSRSparseWeightPatch(name, indices, values, full_shape)` and `build_vllm_sparse_weight_patches(...)` validating `full_shape` presence, non-negative dims, and index bounds `[0, prod(full_shape))`, emitting native vLLM `SparseWeightPatch` when importable.
   - Clarified in `apply_vllm_sparse_patch` docstring that multi-GPU TP/EP production sync should use `SparseWeightPatch` + `SparseNCCLTrainerWeightTransferEngine`.
6. **`DRIFT #3` — SGLang byte-counted `FlattenedTensorMetadata.numel` (`runtime/tensor_bucket.py`)**:
   - Preserved default element-count `numel` in `ZipSRFlattenedTensorBucket` and added `sglang_byte_numel: bool = False` on `__init__` / `empty` plus `to_sglang_metadata()` returning byte spans (`end_idx - start_idx`).

## Disclosed Boundaries

- Live multi-GPU tests against installed `vllm==0.35.0` (`torch==2.14.0`) or `sglang==1.0.1` (`torch==2.15.0`) and runtime execution on Python `3.14` were not run in this CPU-mocked patch release; all new paths are verified with faithful protocol-level CPU unit tests (`tests/cpu/test_v028_post1_vllm_sglang_compat.py`).
- Existing historical references to the renamed `volcengine/verl` repository in `docs/upstream_prs/verl_v1_pr.md` are retained with explicit rename context (`verl-project/verl`).
