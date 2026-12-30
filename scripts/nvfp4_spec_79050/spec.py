"""Tiny run: Qwen3-0.6B, NVFP4 KV cache, n-gram speculative decode. argv: label spec(0/1)"""
import sys, time, hashlib, logging
from vllm import LLM, SamplingParams
def main():
    tag, spec = sys.argv[1], int(sys.argv[2])
    kw = dict(speculative_config=dict(method="ngram", num_speculative_tokens=3, prompt_lookup_max=4)) if spec else {}
    llm = LLM("Qwen/Qwen3-0.6B-FP8", kv_cache_dtype="nvfp4", max_model_len=2048, max_num_seqs=4,
              gpu_memory_utilization=0.3, kv_cache_memory_bytes=1 << 30, disable_log_stats=False,
              attention_config={"backend": "FLASHINFER"}, **kw)
    p = ["Repeat this list three times: apple, pear, plum, fig, kiwi, lime, date, melon.\n" * 2,
         "Count: 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15",
         "The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is",
         "def add(a, b):\n    return a + b\n\ndef sub(a, b):\n"]
    s = SamplingParams(temperature=0, max_tokens=128, ignore_eos=True)
    llm.generate(p, s, use_tqdm=False)
    t = time.perf_counter(); o = llm.generate(p, s, use_tqdm=False); dt = time.perf_counter() - t
    for x in o: print("OUT", tag, spec, hashlib.md5(str(list(x.outputs[0].token_ids)).encode()).hexdigest()[:8], repr(x.outputs[0].text[:90]), flush=True)
    print("TIME", tag, spec, round(dt, 3), flush=True)
    for m in llm.get_metrics():
        if "spec_decode" in m.name and hasattr(m, "value"): print("MET", tag, m.name, m.value, flush=True)
if __name__ == "__main__": main()
