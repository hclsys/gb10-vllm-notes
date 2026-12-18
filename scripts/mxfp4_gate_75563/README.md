# vllm#75563 MXFP4 kernel pick on GB10

main `956def4013` vs PR `7d1779d693`, flashinfer 0.7.3.

- `pick_kernel.py`: which kernel `init_mxfp4_linear_kernel` picks. Output: `pick_main.txt`, `pick_pr.txt`.
- `probe2.py`: runs the FlashInfer MXFP4 GEMM main picks for W4A4. Fails with `SM12x cute-dsl requires NVFP4 with 128x4 scales` (`probe2_main.txt`).
- `nvfp4_ctrl.py`: b12x dense GEMM, NVFP4 compiles, MXFP4 doesn't (flashinfer#9606).
