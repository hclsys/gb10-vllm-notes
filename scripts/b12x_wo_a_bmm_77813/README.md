# Grouped MXFP8 BMM (DeepSeek V4 wo_a) on GB10: emulation vs b12x (vllm#77813)

GB10 (sm_121), PR 5e16ce01a1 merged with main 33e7ce744c, FlashInfer 0.7.7, torch 2.14.0+cu132. GPU clock locked to 2000 MHz (thermal).

- `bench.py`, `run1.txt`, `run2.txt`: us per layer, arms swapped between the two runs
- `edge.py`, `edge.txt`: odd token counts, each row compared with the same row in a T=1100 batch
- `main_999a4e760a/`, `py312_cu130/`: older runs
