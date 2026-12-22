# vllm#76583 on GB10: Humming vs Marlin, dense WNA16

Head `22cb3faffc`, humming-kernels 0.1.21.post1, torch 2.14.0+cu130. GPU clock locked to 2000 MHz (thermal).

- `bench_wna16_linear.py`: pytest file, copy into `tests/quantization/` of the PR tree and run with `-s`.
- Compressed-tensors W4A16 / W8A16 `ReplicatedLinear`, `--linear-backend marlin` vs `humming`.
- Each CUDA graph cycles layer copies (>= 96 MiB) so weights come from DRAM, not L2.
- `bench_cold_run1.txt`, `bench_cold_run2.txt`: the two DRAM runs.
- `bench_l2hot_single_layer.txt`: first run, one layer looped (weights in L2). Kept to show the difference.

| scheme | sum (run1 / run2) |
| - | - |
| int4 g128 sym | 1.298x / 1.286x |
| int4 g128 asym | 1.293x / 1.298x |
| int4 g32 sym | 1.346x / 1.338x |
| int8 g128 sym | 1.652x / 1.631x |
