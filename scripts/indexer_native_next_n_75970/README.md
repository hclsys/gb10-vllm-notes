# #75970 on GB10: native next_n paged MQA logits

PR: https://github.com/vllm-project/vllm/pull/75970 (head `69a5ab7858`).
GB10 (DGX Spark, sm_121a, 48 SMs), torch 2.14.0+cu130. GPU clock locked to 2000 MHz (thermal).

DeepGEMM: the PR needs upstream pin `462baad` (SM120 multi-atom paged MQA logits).
Built locally with `python setup.py build_ext --inplace`, then dropped into `vllm/third_party/deep_gemm` of the PR tree.

`bench.py`: native `(B, next_n)` vs flattened `(B*next_n, 1)`, H 32/64, next_n 3/4/5/8, B x ctx 1 x 4k to 4 x 256k (48 cells).

- Hot = CUDA graph of 10 calls, median of 11 replays. Cold = 64 MiB L2 flush, median of 15.
- Bit-exact in all 48 cells.
- Sum 16495 -> 9477 us hot (1.74x), 19784 -> 11680 us cold (1.69x).
- next_n=3 loses in some cells, worst 16 x 16k H32: 164 -> 310 us (0.52x).

`recheck.py`: reruns the slow cells in fresh processes. 16 x 16k reproduced at 0.52x twice.

Why: KV comes from DRAM once per request only when the SMs sharing that request sit at the same KV offset.
Flattened 48 rows on 48 SMs line up; native 32 atoms don't. Same thing makes flattened next_n=5 at 4 x 256k ~4x slower than next_n=4 (~235 GB/s, LPDDR5X limit).

```
cd <pr tree>
PYTHONPATH=$PWD taskset -c 5-9,15-19 python bench.py
```
