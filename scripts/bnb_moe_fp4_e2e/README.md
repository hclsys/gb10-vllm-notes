vllm-bnb-plugin PR #14 on GB10 (DGX Spark, sm_121): fp4 MoE experts through `LLM.generate`.

- vLLM main `999a4e760a`, bitsandbytes 0.51.0, plugin main `d4914a9` vs PR `79ad7b8`
- `python e2e.py q fp4` = packed fp4 experts, `python e2e.py ref fp4` = same weights dequantized to fp16 (also `nf4`)
- install the plugin first, or vLLM says "Unknown quantization method: bitsandbytes"
- tokens equal to ref: fp4 main 0/64, PR 64/64. nf4 64/64 on both. Raw tokens in `tokens.txt` (`src_base` = plugin main)
