"""Decode ms/step vs context, Qwen3-0.6B-FP8, NVFP4 KV cache, no speculation. argv: label"""
import sys, time, random, statistics as S
from vllm import LLM, SamplingParams
def main():
    tag = sys.argv[1]
    llm = LLM("Qwen/Qwen3-0.6B-FP8", kv_cache_dtype="nvfp4", max_model_len=17000, max_num_seqs=32,
              gpu_memory_utilization=0.3, kv_cache_memory_bytes=6 << 30, enable_prefix_caching=True,
              attention_config={"backend": "FLASHINFER"})
    rnd = random.Random(0)
    def gen(p, n):
        t = time.perf_counter()
        llm.generate(p, SamplingParams(temperature=0, max_tokens=n, ignore_eos=True), use_tqdm=False)
        return time.perf_counter() - t
    for ctx, b in ((256, 1), (256, 32), (1024, 1), (1024, 8), (1024, 32), (4096, 1), (4096, 8), (4096, 32), (16384, 1), (16384, 8)):
        p = [{"prompt_token_ids": [rnd.randrange(1000, 90000) for _ in range(ctx)]} for _ in range(b)]
        gen(p, 1)  # fills the prefix cache, so the timed calls are nearly all decode
        r = [(gen(p, 129) - gen(p, 1)) / 128 * 1e3 for _ in range(3)]
        print(f"CTX {tag} {ctx} {b} {S.median(r):.3f} min {min(r):.3f} max {max(r):.3f}", flush=True)
if __name__ == "__main__": main()
