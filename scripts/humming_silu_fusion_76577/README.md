# #76577 on GB10: SiLU-and-mul fused into Humming input quant

PR: https://github.com/vllm-project/vllm/pull/76577 (head `de4f0bcecd`).
GB10 (DGX Spark, sm_121), torch 2.14.0+cu130, humming-kernels 0.1.21.post1. GPU clock locked to 2000 MHz (thermal).

- `pr_tests.txt`: manual fusion 56 passed, contract `-k humming` 6 passed, fused_quant_activation 177 passed / 14 skipped.
- `bench_silu_humming.py`: SiluAndMul -> Humming ReplicatedLinear (ModelOpt MXFP8 / NVFP4), K x N 12288 x 4096 and 17408 x 5120, M 1-4096.
  - unfused `lin(act(x))` vs fused `lin(maybe_fused_act_quant(act, x, lin))`, CUDA graph, 200 replays x 5, median.
  - Sum: mxfp8 1.15x (both runs), nvfp4 1.19x / 1.20x. Max 1.36x (nvfp4 12288 x 4096, M=256).

Run inside the PR tree (needs vLLM's test fixtures):

    cp bench_silu_humming.py tests/compile/passes/
    pytest -s -q tests/compile/passes/bench_silu_humming.py
