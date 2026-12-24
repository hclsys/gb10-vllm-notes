# vllm#77357: Inkling 2 NVFP4 / MXFP8 expert tiling on GB10

- `bench_mini_moe_fmt.py`: Mini MoE layer, copy into `tests/models/inkling2/` and run with pytest.
- `run*_src_base.txt` / `run*_src_pr.txt`: A/B/B/A, base vs PR `bc546801ca`.
- `alt*_BMxBNxwarps.txt`: NVFP4 `tile=128` block size screen, forward then reverse.
- GPU clock locked to 2000 MHz (thermal).
