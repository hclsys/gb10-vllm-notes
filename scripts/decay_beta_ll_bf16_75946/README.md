# #75946 on GB10: Mistral 5 `w_decay_beta` decode GEMM, ll_bf16 vs cuBLAS

PR: https://github.com/vllm-project/vllm/pull/75946 (head `7c4235585f`).
GB10 (DGX Spark, sm_121, 48 SMs), torch 2.14.0+cu130. GPU clock locked to 2000 MHz (thermal).

`bench.py`: `_ll_bf16_linear` (PR path) vs `torch.mm` (main path), K 3072, N 24 (TP4 rank) and 96 (TP1),
M 1 to 32. CUDA graph of 50 calls, median of 15 replays, us per call. Max abs error vs fp64.

Arms in `bench.txt`, A/B/B/A: PR alone, PR + #75503's `ll_bf16.py` (head `c932341034`).

- M 1 to 4 (dot-product kernel): 1.4 to 2.4 us vs 3.0 to 16.0 for cuBLAS.
- PR alone, M >= 5, split-K (6, 4): slower than cuBLAS at N 96 M 8/16/32 and N 24 M 32.
- With #75503 (2, 4): no cell slower than cuBLAS. Sum over 16 cells: cuBLAS 185.1 us, PR 73.6, PR + #75503 42.1.

Run (overlay of the PR tree on the nightly venv):

```
PYTHONPATH=<pr tree> taskset -c 5-9,15-19 python bench.py
```
