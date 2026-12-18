# #75384: b12x vs FlashInfer CUTLASS for MXFP8 linears, GB10

GB10 (DGX Spark, sm_121, 48 SMs). GPU clock locked to 2000 MHz (thermal).
PR head 713632c794 overlaid on the nightly venv (flashinfer 0.7.3, torch 2.14.0+cu130).

- Calls the two `apply_weights` paths directly: `mxfp8_e4m3_quantize` + `mm_mxfp8(backend="cutlass")` vs `b12x.gemm.mxfp8_linear.mm`. bf16 `x @ w.t()` as reference.
- `bench_cold*.py` rotate weight copies (>= 96 MiB) so weights are not L2-resident. `bench_warm_l2.py` is the first, warm-L2 pass (4096x4096 fits in L2 and looks faster there).
- µs per GEMM, median of 5 x 200 (30 for big M). Two runs each, `cold_*run1/2.txt`.

```
PYTHONPATH=<overlay>/src taskset -c 5-9,15-19 python bench_cold.py
```

## Update: CUDA graph (answers the author's question)

`bench_graph.py`: each arm captured in a `torch.cuda.CUDAGraph` over the rotated copies, `graph2_run1/2.txt`.
- The eager b12x floor (150-180 µs) was host launch time. Under graphs M 32-128 is a tie on all 8 shapes (within ~5%, worst +7%); b12x 2.6-3.8x faster at M <= 16, 1.3-1.5x at M=512.
- `b12x pack_weight` aliases its fp8 input, so the eager scripts' b12x copies shared one weight (small shapes in L2). `bench_graph.py` packs each clone.
