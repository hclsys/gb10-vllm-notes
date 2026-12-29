# Nano's config cut to 4 layers, random weights, long prompts. Records the head count of every contiguous scoring call.
import json, sys, time, collections, random
import torch
arm = sys.argv[1]
import vllm.model_executor.layers.sparse_attn_indexer as si
calls = collections.Counter(); real = si.fp8_fp4_mqa_logits
def spy(q, *a, **k):
    calls[(q[0].shape[1])] += 1
    return real(q, *a, **k)
si.fp8_fp4_mqa_logits = spy
from vllm import LLM, SamplingParams
spent = [0.0]; fwd = si.SparseAttnIndexer.forward
def timed(self, *a, **k):
    if torch.cuda.is_current_stream_capturing(): return fwd(self, *a, **k)
    torch.cuda.synchronize(); t = time.perf_counter(); r = fwd(self, *a, **k); torch.cuda.synchronize()
    spent[0] += time.perf_counter() - t; return r
si.SparseAttnIndexer.forward = timed
OV = {"text_config": {"num_hidden_layers": 4, "hybrid_layer_pattern": "M-M*-M-",
      "layer_types": ["linear_attention", "linear_attention", "full_attention", "linear_attention"],
      "ffn_layer_types": ["dense", "none", "dense", "dense"], "index_topk_pattern": ["D", "D", "F", "D"]}}
if __name__ == "__main__":
    llm = LLM("hf", config_format="mistral", tokenizer_mode="mistral", skip_tokenizer_init=True, load_format="dummy",
              hf_overrides=OV, max_model_len=140000, max_num_seqs=4, enable_prefix_caching=False,
              gpu_memory_utilization=0.3, kv_cache_memory_bytes=2 << 30, limit_mm_per_prompt={"image": 0}, seed=0)
    rng = random.Random(0); out = {}
    calls.clear()
    for n in (65536, 131072):
        p = [rng.randrange(100, 260000) for _ in range(n)]; ts = []; ix = []
        for i in range(4):
            spent[0] = 0.0; t = time.perf_counter()
            r = llm.generate([{"prompt_token_ids": p}], SamplingParams(max_tokens=16, temperature=0, ignore_eos=True, logprobs=5, detokenize=False), use_tqdm=False)[0].outputs[0]
            ts.append(time.perf_counter() - t); ix.append(round(spent[0], 4))
        out[n] = dict(tokens=list(r.token_ids), lp=[{k: v.logprob for k, v in d.items()} for d in r.logprobs])
        print("RESULT", arm, n, "heads", dict(calls), "s", [round(x, 3) for x in ts], "indexer_s", ix, "first", list(r.token_ids)[:4], flush=True); calls.clear()
    json.dump(out, open(f"outT_{arm}.json", "w"))
