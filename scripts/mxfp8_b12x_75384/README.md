# #75384: b12x vs FlashInfer CUTLASS for MXFP8 linears, GB10

GB10 (DGX Spark, sm_121, 48 SMs). GPU clock locked to 2000 MHz (thermal).
PR head 713632c794 overlaid on the nightly venv (flashinfer 0.7.3, torch 2.14.0+cu130).

- Calls the two `apply_weights` paths directly: `mxfp8_e4m3_quantize` + `mm_mxfp8(backend="cutlass")` vs `b12x.gemm.mxfp8_linear.mm`. bf16 `x @ w.t()` as reference.
- `bench_cold*.py` rotate weight copies (>= 96 MiB) so weights are not L2-resident. `bench_warm_l2.py` is the first, warm-L2 pass (4096x4096 fits in L2 and looks faster there).
- µs per GEMM, median of 5 x 200 (30 for big M). Two runs each, `cold_*run1/2.txt`.

```
PYTHONPATH=<overlay>/src taskset -c 5-9,15-19 python bench_cold.py
```
