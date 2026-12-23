# vllm#70465 on GB10: Inkling-2-Mini native MXFP8 expert GEMM

GB10 (DGX Spark, sm_121), torch 2.14.0+cu130. GPU clock locked to 2000 MHz (thermal).
PR `d0b21ef3c5` vs merge base `714ca9c79e`, plus a one-line variant (`plan.tile in (128, 256)`).

- `bench_mini_moe.py`: full Mini MoE layer (H 2304, I 1152, 128 experts, top 8), CUDA graph, 4 layer copies so weights come from DRAM. `BENCH_MS` picks the token counts.
- `run1..4_*.txt`: A/B/B/A base / PR / PR / base, us per layer.
- `t256_run1..4_*.txt`: A/B/B/A PR / tile-256 native / tile-256 native / PR.
- `dump_out.py`: saves outputs at M 1024 and 8192 for a cross-tree diff.

Result: tile 128 (M 1024-4096) 1.73-2.09x, other tiles flat. Tile 256 native adds 2.17-2.23x at M 6144-16384.
