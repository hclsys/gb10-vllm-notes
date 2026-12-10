# vllm#73348 on GB10: hc_up_gate_mix_triton vs unfused

Run with the PR overlaid (`scripts/overlay.sh`), pinned to the big cores:

    taskset -c 5-9 python bench.py

GB10 (12.1), bf16, GPU clock locked to 2000 MHz (thermal), PR head be061be4d7:

| M | 2560/320 unfused (us) | triton | 2048/256 unfused | triton |
|---:|---:|---:|---:|---:|
| 33 | 31.8 | 22.6 | 32.0 | 22.6 |
| 64 | 32.2 | 22.7 | 32.0 | 22.8 |
| 128 | 32.2 | 22.8 | 32.4 | 22.7 |
| 512 | 139.7 | 67.7 | 74.5 | 44.1 |
| 2048 | 697.4 | 362.9 | 560.1 | 248.9 |
| 8192 | 3052.2 | 1428.6 | 2089.5 | 961.1 |
