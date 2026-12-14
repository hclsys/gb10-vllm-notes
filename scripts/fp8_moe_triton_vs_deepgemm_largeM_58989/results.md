# vllm#58989 large-M check on GB10

Triton (`fused_experts`) vs DeepGEMM (`DeepGemmExperts` via `FusedMoEKernel`), block-FP8 [128,128], UE8M0 scales.
vLLM main 23e48cfeca, eager, CUDA events, A/B/B/A per seed, median of 6 seeds. Positive = Triton slower.
Triton on its default config (no GB10 tuning file for these shapes). GPU clock locked to 2000 MHz (thermal).
`tdg.py` is `make_block_quant_fp8_weights` copied from `tests/kernels/moe/test_deepgemm.py`.

| TP1 shape (E / K / I / top-k) | M=1024 | M=2048 | M=4096 | M=8192 |
|---|---:|---:|---:|---:|
| 128 / 2048 / 768 / 8 | -22.5% | -17.8% | -8.9% | +8.3% |
| 64 / 2048 / 1408 / 6 | -17.4% | -10.6% | -2.7% | +18.0% |

Raw:

```
E=128 K=2048 I=768 top8 M=1024: triton 3.486 ms, deepgemm 4.499 ms, triton vs DG median -22.5% (seeds -23.1..-22.3), rel diff max 0.0118
E=128 K=2048 I=768 top8 M=2048: triton 4.414 ms, deepgemm 5.362 ms, triton vs DG median -17.8% (seeds -19.0..-17.3), rel diff max 0.0118
E=128 K=2048 I=768 top8 M=4096: triton 6.362 ms, deepgemm 6.989 ms, triton vs DG median -8.9% (seeds -9.5..-8.1), rel diff max 0.0117
E=128 K=2048 I=768 top8 M=8192: triton 11.204 ms, deepgemm 10.351 ms, triton vs DG median +8.3% (seeds +7.1..+9.8), rel diff max 0.0117
E=64 K=2048 I=1408 top6 M=1024: triton 3.308 ms, deepgemm 4.006 ms, triton vs DG median -17.4% (seeds -18.0..-16.6), rel diff max 0.0117
E=64 K=2048 I=1408 top6 M=2048: triton 4.388 ms, deepgemm 4.887 ms, triton vs DG median -10.6% (seeds -11.8..-9.0), rel diff max 0.0119
E=64 K=2048 I=1408 top6 M=4096: triton 6.866 ms, deepgemm 7.066 ms, triton vs DG median -2.7% (seeds -4.1..-1.1), rel diff max 0.0117
E=64 K=2048 I=1408 top6 M=8192: triton 13.501 ms, deepgemm 11.447 ms, triton vs DG median +18.0% (seeds +17.4..+19.1), rel diff max 0.0117
```
Run: `PYTHONPATH=<vllm main overlay>:. VLLM_USE_DEEP_GEMM=1 python bench.py 1024 2048 4096 8192`
