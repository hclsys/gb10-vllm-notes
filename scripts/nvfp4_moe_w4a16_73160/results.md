# #73160 small-batch NVFP4 MoE (W4A16) on GB10

PR commit ba480ce686 (base e81f0740e4). GPU clock locked to 2000 MHz (thermal). Cores 5-9.

## Build

`cvt.rn.bf16x2.e2m1x2` (in `nvfp4_moe_w4a16.cuh`), probe `cvt_probe.cu`, sm_121a / sm_121f / sm_120f:

| nvcc | f16x2.e2m1x2 | bf16x2.e2m1x2 |
|---|---|---|
| 13.0 (DGX OS `/usr/local/cuda-13.0`) | ok | ptxas: Unexpected instruction types specified for 'cvt' |
| 13.2 (pip) | | ok |
| 13.5 (pip) | | ok |

CMake entry is `ARCHS 12.8: 12.0af 12.1af`, so a 12.8-13.0 build compiles this file and fails.
Op built here with nvcc 13.5 (`build.py`, `-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK`, cudart 13.0), registered into `_moe_C` (`gen_wrap.py`).

## Tests (overlay, PR python + nightly .so + this op)

- `pytest tests/kernels/moe/test_b12x.py -k small_batch` -> 12 passed in 14.36s
- whole `test_b12x.py` -> 61 passed, 3 failed; same 3 (`compressed_csf_scales_match_decoded_scales[160/320/640]`) fail on the base too

## Bench

`bench_small_batch_test.py`: same layer and weights, `_small_batch` on (w4a16) vs off (b12x W4A4), random routing from the test case, top-8, CUDA graph replay, cold L2, median of 100, order A/B/B/A.

```
E=128 H=2048 I=768  us (CUDA graph replay, cold L2, median of 100)
M= 1  w4a16   163.6 /   163.6   b12x   170.8 /   170.8   x1.04
M= 2  w4a16   257.8 /   257.8   b12x   260.8 /   259.9   x1.01
M= 4  w4a16   423.6 /   423.6   b12x   435.0 /   435.0   x1.03
M= 8  w4a16   746.4 /   746.9   b12x   763.5 /   761.2   x1.02
M=16  w4a16  1165.0 /  1158.8   b12x  1104.6 /  1103.6   x0.95
E=256 H=2048 I=512  us (CUDA graph replay, cold L2, median of 100)
M= 1  w4a16   126.7 /   126.7   b12x   130.6 /   130.1   x1.03
M= 2  w4a16   196.3 /   196.3   b12x   197.3 /   197.3   x1.01
M= 4  w4a16   312.1 /   312.1   b12x   320.4 /   320.4   x1.03
M= 8  w4a16   527.1 /   526.4   b12x   541.4 /   540.4   x1.03
M=16  w4a16   910.0 /   910.0   b12x   880.8 /   881.8   x0.97
```
