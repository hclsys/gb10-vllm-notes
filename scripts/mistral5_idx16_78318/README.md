# vllm#78318: 16 vs 32 indexer heads on GB10

Contiguous FP8 MQA logits from the DeepGEMM packaged in vLLM main `999a4e760a`. Four live heads padded to 32, against the first 16 columns copied out. Copy time is included.

Run: `python bench.py` with vLLM on the path. GB10 (sm_121), torch 2.14.0+cu132, GPU clock locked to 2000 MHz (thermal). `run1.txt` and `run2.txt` are two fresh processes.

`bench_small.py` (`small1.txt`, `small2.txt`): the same call with 1 to 512 query rows.
