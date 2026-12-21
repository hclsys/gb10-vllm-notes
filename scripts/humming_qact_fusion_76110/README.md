# #76110 on GB10: QuantizedActivation fusion for Humming linears

PR: https://github.com/vllm-project/vllm/pull/76110 (head `4722d8d22f`).
GB10 (DGX Spark, sm_121), torch 2.14.0+cu130, humming-kernels 0.1.21.post1. GPU clock locked to 2000 MHz (thermal).

- `pr_tests.txt`: `tests/fusion/test_quant_activation_contract.py` 14 passed / 1 skipped (XPU only), `tests/models/qwen3_5/test_gemma_add_rms_norm_quant.py` 221 passed / 24 skipped.
- `bench.py`: Gemma RMSNorm -> Humming linear, K=5120, N 10240 / 34816, M 1-1024, NVFP4 and MXFP8 row-major SF.
  - unfused: flashinfer `gemma_rmsnorm` -> linear (quantizes its own input)
  - fused: `gemma_add_rms_norm_quant` -> linear(`QuantizedActivation`)
  - CUDA graph, 200 replays x 5, median. Two runs: sum 15622 -> 15263 us (1.024x), 1.021x.

    cd <pr tree>; PYTHONPATH=<humming 0.1.21.post1>:$PWD taskset -c 5-9,15-19 python bench.py
