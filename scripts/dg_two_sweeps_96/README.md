DeepGEMM PR #96 (two sweeps for next_n=4 paged MQA) on GB10 (DGX Spark, sm_121, 48 SMs). GPU clock locked to 2000 MHz (thermal).

- vLLM main `999a4e760a` packaged DeepGEMM, only `sm120_paged_mqa_logits.cuh` swapped for the PR's (e1ee7fe)
- `python bench.py base` / `python bench.py patch`, separate `DG_JIT_CACHE_DIR`, order base patch patch base
- columns in the logs: arm, requests, K tokens, mixed lengths, native us, flattened us, bitwise check
- bench is the PR author's script with GB10 shapes, plus the flattened time
