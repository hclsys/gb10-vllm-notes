# #77912 on GB10: max error vs reference and decode time, main vs PR.
# usage: cd <tree>; PYTHONPATH=$PWD python probe.py
import statistics, sys, torch
from types import SimpleNamespace
import tests.v1.attention.test_flashinfer_softcap as T
from vllm.config import AttentionConfig, CUDAGraphMode, set_current_vllm_config
fi = T.fi
def cfg(dt):
    ns = SimpleNamespace
    return ns(model_config=ns(dtype=T.DTYPE, max_model_len=8192, get_num_attention_heads=lambda _: 32, get_num_kv_heads=lambda _: 8, hf_text_config=ns(), is_mm_prefix_lm=False),
      attention_config=AttentionConfig(), cache_config=ns(cache_dtype=dt, get_resolved_kv_cache_layout=lambda: T.KVCacheLayout.LBHNC),
      compilation_config=ns(static_forward_context={}, cudagraph_mode=CUDAGraphMode.NONE), parallel_config=ns(decode_context_parallel_size=1, cp_kv_cache_interleave_size=1),
      scheduler_config=ns(max_num_batched_tokens=8192, max_num_seqs=64), speculative_config=None, num_speculative_tokens=0, diffusion_config=None)
CASES = {"gemma2_cap50": ((32,16,128),50.0,None,"auto"), "gemma2_swa_cap50": ((16,8,256),50.0,64,"auto"), "gqa6_cap30": ((48,8,128),30.0,None,"auto"), "fp8_kv_cap50": ((32,8,128),50.0,None,"fp8"), "control": ((32,8,128),None,None,"auto")}
def setup(shape, cap, swa, dt, seqs, qlens):
    c = cfg(dt); h, kh, d = shape
    ctx = set_current_vllm_config(c); ctx.__enter__()
    layer = T._layer(c, cap, shape=shape, swa=swa); b = T._builder(c)
    com = T.create_common_attn_metadata(T.BatchSpec(seqs, qlens), 16, T.DEVICE, arange_block_indices=True)
    com.block_table_tensor.add_(1); L = seqs[0]
    rng = torch.Generator(device="cuda").manual_seed(42); kw = dict(dtype=T.DTYPE, device="cuda", generator=rng)
    kv = torch.randn(len(seqs), L, kh, 2*d, **kw).to(b.kv_cache_dtype)
    cache = kv.new_zeros((1 + com.block_table_tensor.numel(), kh, 16, 2*d))
    cache[1:].copy_(kv.view(-1, 16, kh, 2*d).transpose(1, 2))
    if dt == "fp8": cache = cache.view(torch.uint8)
    q = torch.randn(sum(qlens), h, d, **kw) * 10
    return ctx, layer, b.build(0, com), kv.chunk(2, dim=-1), cache, q
for name, (shape, cap, swa, dt) in CASES.items():
    ctx, layer, md, (k, v), cache, q = setup(shape, cap, swa, dt, [128,128], [1,128])
    out = layer.impl.forward(layer, q, None, None, cache, md, torch.empty_like(q))
    e = [(out[i].float() - T._ref_attention_last_token(q[i], k[r], v[r], shape[2]**-0.5, cap, swa)).abs().max().item() for r, i in enumerate((0,-1))]
    print(f"err {name} decode {e[0]:.6f} ({type(md.decode).__name__}) prefill {e[1]:.6f} ({type(md.prefill).__name__})", flush=True); ctx.__exit__(None,None,None)
for name in ("gemma2_cap50", "gemma2_swa_cap50", "control"):
    shape, cap, swa, dt = CASES[name]
    for B, L in ((1,1024),(1,4096),(16,1024),(16,4096),(64,1024)):
        ctx, layer, md, _, cache, q = setup(shape, cap, swa, dt, [L]*B, [1]*B); o = torch.empty_like(q)
        f = lambda: layer.impl.forward(layer, q, None, None, cache, md, o)
        for _ in range(20): f()
        s = []
        for _ in range(7):
            a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); [f() for _ in range(100)]; z.record(); torch.cuda.synchronize(); s.append(a.elapsed_time(z) * 10)
        print(f"time {name} B={B} L={L} {statistics.median(s):.1f} us {type(md.decode).__name__}", flush=True); ctx.__exit__(None,None,None); del cache
