# Batch-invariant tiles on GB10 (vllm#78359)

GB10, 48 SMs, torch 2.14.0+cu132, vLLM main 999a4e760. GPU clock locked to 2000 MHz (thermal). Nothing else heavy on the GPU.

- `bench_fp8.py`: FP8, 64x64 vs 128x128 at M > 256. Loads `./tiles.so`, built from `tiles.cu` in `../sm120_fp8_wave_tiles_77091/`. Runs: `fp8_1.csv`, `fp8_2.csv`.
- `bench_fp8_small.py`: FP8 at M <= 32, 16x64 and 32x64 vs 64x64. Runs: `fp8s_1.csv`, `fp8s_2.csv`.
- `bench_fp4.py`: NVFP4 with the shipped kernels. `VLLM_BATCH_INVARIANT=1` = 256x128, `=0` = 128x128 for M <= 256. Run from a vLLM checkout. Order 1, 0, 0, 1: `fp4_*.csv`.
- `table.py`: prints both tables.
