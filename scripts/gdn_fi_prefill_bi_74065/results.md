# vllm#74065: FlashInfer GDN prefill batch invariance on GB10

GB10 (sm_121, 48 SMs), flashinfer 0.7.3, H=16, D=128, backend="flashinfer". One 9000-token sequence.

| compare | output diff | state diff |
|---|---|---|
| alone, run twice, no CP | 0 / 18432000 | 0 / 262144 |
| alone vs packed with 9 others (500-3000 tok), no CP | 0 / 18432000 | 0 / 262144 |
| alone, CP on vs off | 5977878 / 18432000 (max 4.9e-4) | 262130 / 262144 (max 4.0e-3) |

Kernel level only, no e2e run.

    taskset -c 5-9,15-19 python gdn_bi.py
