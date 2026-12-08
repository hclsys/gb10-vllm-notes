# vllm#72760 on GB10: FlexAttention direct-build BLOCK_M on low-smem GPUs

- GB10 (DGX Spark, sm_121, `shared_memory_per_block_optin` 101376 B), torch 2.14.0+cu130.
- GPU clock locked to 2000 MHz (thermal).
- `taskset -c 5-9,15-19 python fx.py <head_dim> 4096`: standalone `torch.compile(flex_attention)`, causal, 16 q heads / 4 kv heads, 4096 tokens, bf16, `BLOCK_SIZE=(128, 64)` mask, kernel options as main vs PR (head 0f73cfdd66). Median of 7 x 10 calls. Fresh `TRITON_CACHE_DIR`.

ms per call:

| head_dim | main BLOCK_M=128 | PR BLOCK_M=32 | BLOCK_M=64 |
|---|---|---|---|
| 64 | 0.571 | 0.904 | 0.634 |
| 128 | 1.231 | 2.246 | 2.305 |
| 256 | out of resource (Required 114688 > 101376) | 4.683 | 3.946 |

- Default paged-KV path uses q_block_size=16, so BLOCK_M=16 on both; this only matters when `flex_attn_q_block_size` is raised.
