# vllm#75503 ll_bf16 router GEMM split-K on GB10

PR head `17345ecb21`. CUDA graph, 200 replays, µs. Base = cuBLAS `torch.mm(out_dtype=float32)`.
GPU clock locked to 2000 MHz (thermal).

`bench.py` -> `bench.txt`: 8 router shapes x M in {1, 2, 4, 5, 8, 16, 32}, split-K (6,4) (2,4) (1,4) (3,4) (4,4).
