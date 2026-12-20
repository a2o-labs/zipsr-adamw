# Benchmarks

Zero-download synthetic micro-benchmarks for verifying `zipsr-adamw` correctness, state footprint, and step latency.

```bash
# Pure CPU smoke benchmark (no GPU required)
CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" python benchmarks/quickstart_synthetic.py --device cpu

# GPU Triton v3 benchmark (CUDA or ROCm host with Triton installed)
python benchmarks/quickstart_synthetic.py --device cuda --steps 20
```

`quickstart_synthetic.py` prints a single JSON line containing device, mode, step count, final loss, elapsed milliseconds, and measured persistent optimizer state bytes.
