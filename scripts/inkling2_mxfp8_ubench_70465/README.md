# vllm#70465 on GB10: Inkling-2-Mini native MXFP8 expert GEMM

GB10 (DGX Spark, sm_121), torch 2.14.0+cu130. GPU clock locked to 2000 MHz (thermal).
PR `d0b21ef3c5` vs merge base `714ca9c79e`, plus a one-line variant (`plan.tile in (128, 256)`).

- `bench_mini_moe.py`: full Mini MoE layer (H 2304, I 1152, 128 experts, top 8), CUDA graph, 4 layer copies so weights come from DRAM. `BENCH_MS` picks the token counts.
- `run1..4_*.txt`: A/B/B/A base / PR / PR / base, us per layer.
- `t256_run1..4_*.txt`: A/B/B/A PR / tile-256 native / tile-256 native / PR.
- `dump_out.py`: saves outputs at M 1024 and 8192 for a cross-tree diff.

Result: tile 128 (M 1024-4096) 1.73-2.09x, other tiles flat. Tile 256 native adds 2.17-2.23x at M 6144-16384.

## Head 949d760057 (native for tile >= 32)

- `h949_run1..4_*.txt`: A/B/B/A base / PR / PR / base, `BENCH_MS=1,8,16,129,256,384,512,768,1024,4096,6144`.
- tile 32: 0.98-1.11x (M 129 lowest, inside drift), tile 64: 1.06-1.18x, tile 128: 1.78-2.11x, tile 256: 2.21-2.22x.

## Head 989de7d5a7 (native for every tile)

- `h989_run1..4_*.txt`: A/B/B/A base / PR / PR / base, `BENCH_MS=1,4,8,9,16,129,256,512,1024,4096,8192`.
- tile <= 32: 0.99-1.03x (flat, inside drift), tile 64: 1.07-1.09x, tile 128: 1.80-2.12x, M 8192: 2.23x.
- `test_moe_src989.txt`: 109 passed, 11 skipped (fresh `TRITON_CACHE_DIR`; an earlier `[200-nvfp4]` failure was a stale local Triton cache, not the PR).
