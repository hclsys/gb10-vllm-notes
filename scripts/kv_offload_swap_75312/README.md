# vllm#75312 KV offload CPU->GPU swap on GB10

PR head 59cade68e6. GB10 (48 SMs, 1536 threads/SM, unified LPDDR5X), GPU clock locked to 2000 MHz (thermal).

- pinned host src (`pin_memory`), random src order, contiguous GPU dst, 512 MiB per size (max 1M descriptors)
- DMA = `ops.swap_blocks_batch` (cuMemcpyBatchAsync), T<n> = PR Triton kernel with n programs; T28 = PR auto grid on GB10
- GiB/s, median of 7 after 2 warmup, 2 runs (run1.txt, run2.txt)

```
cd <overlay>/src && PYTHONPATH=$PWD taskset -c 5-9,15-19 python bench.py
```
