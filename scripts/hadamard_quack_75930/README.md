# #75930 on GB10: QuACK Walsh-Hadamard input rotation

PR: https://github.com/vllm-project/vllm/pull/75930 (head `c1038f673c`).
GB10 (DGX Spark, sm_121a), QuACK 0.6.5, torch 2.14.0+cu130. GPU clock locked to 2000 MHz (thermal).

`bench.py`:

1. Size cap: raw QuACK and the PR's probe at block 32 / 256 / 4096 / 16384 / 32768.
   - 16384 and below: kernel taken.
   - 32768: QuACK wants 196608 B smem (bf16), sm_121a max 101376, launch rejected, probe returns None.
2. `block_hadamard_rotate` under CUDA graph, QuACK vs the fp32 matmul path, K 4096 / 14336, block 32 / 256,
   M 1 to 4096, bf16 + fp16 (32 cells). Max error in rounding steps for both paths.
   - QuACK 2.6x to 12.5x faster, sum 32674 us -> 5611 us. Same error in every cell (<= 0.499).

`tests/quantization/test_input_hadamard.py` on the PR tree: 47 passed, 6 skipped in 26.35s.

```
PYTHONPATH=<pr tree> taskset -c 5-9,15-19 python bench.py
```
