# bf16 F.linear + large bias on GB10 (vllm#76869, pytorch#207005)

torch 2.14.0+cu130, cuBLASLt 13000, GB10 (sm_121). GPU clock locked to 2000 MHz (thermal).

- `repro.py`: the pytorch#207005 repro over Qwen2.5 0.5B/1.5B/3B/7B fused QKV shapes x M 1-1024, bias 316.
  - `run1.txt`, `run2.txt`: 14/48 bad with `allow_bf16_reduced_precision_reduction=True` (default), 0/48 with False. Same 14 both runs.
- `repro_sepbias.py`: bias added outside the GEMM, flag on: 0/48 bad (`sepbias.txt`).
- `perf.py`: flag on vs off, 8 shapes x 8 M, with and without bias, CUDA graph, weights from DRAM.
  - `perf_run1.txt`, `perf_run2.txt`: sum 1.01x slower with bias, 1.00x without. Bias GEMMs at M 32-64 are 1.06-1.56x slower (the fast split-K cases that are wrong).
