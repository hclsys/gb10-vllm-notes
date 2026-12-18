# vllm#75615 ll_fp32w router GEMM on GB10

PR head `9721895302`. CUDA graph, 200 calls, median of 7, base = `F.linear(x.float(), w)`.
GPU clock locked to 2000 MHz (thermal).

`bench.py` -> `bench.txt` (9 router shapes, M 1-32, bf16 and fp32 activations).
