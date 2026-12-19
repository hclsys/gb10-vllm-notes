# vllm#75723 SM12x ll GEMM test bound on GB10

PR head `c5a8c5b62b`, base `9d96fcd576`. cuBLAS 13.1.1.3, torch 2.14.0+cu130.

`bench.py` -> `bench.txt`:
- worst `|out - fp64 ref| - rounding` over seeds 0-63, bf16/fp32 out, 1/4/8/16 tokens, shapes 131x130 and 6552x2304.
- which `torch.mm` row counts match the kernel bit for bit at 6552x2304 (1 token repeated).
