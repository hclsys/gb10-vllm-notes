# old: per_token_group_quant_fp8 + deepgemm_moe_permute; new: quantize_and_scatter. CUDA-graph replay timing.
import sys, torch
from vllm.model_executor.layers.fused_moe import deep_gemm_utils as dg
from vllm.model_executor.layers.fused_moe.sm120_quant_scatter import quantize_and_scatter
from vllm.model_executor.layers.quantization.utils.fp8_utils import per_token_group_quant_fp8
k, top_k, experts = 4096, 6, 256
def bench(fn, iters=500):
    fn(); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(50): g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters): g.replay()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000 / iters  # us
for m in [1, 2, 4, 8, 16]:
    gen = torch.Generator().manual_seed(7 + m)
    x = torch.randn((m, k), generator=gen).to("cuda", torch.bfloat16)
    ids = (torch.randperm(experts, generator=gen)[: m * top_k].reshape(m, top_k) if m * top_k <= experts
           else torch.randint(0, experts, (m, top_k), generator=gen)).to("cuda", torch.int32)
    cap, align = dg.compute_aligned_M_and_alignment(m, top_k, experts, dg.get_mk_alignment_for_contiguous_layout()[0], None)
    dest = torch.empty((cap, k), device="cuda", dtype=torch.float8_e4m3fn)
    common = dict(topk_ids=ids, local_num_experts=experts, expert_map=None, expert_tokens_meta=None, use_psum_layout=False)
    def old():
        q, s = per_token_group_quant_fp8(x, 128, use_ue8m0=True)
        return dg.deepgemm_moe_permute(aq=q, aq_scale=s, **common)
    def new():
        return quantize_and_scatter(x, ids, dest, experts, align)
    to, tn = bench(old), bench(new)
    print(f"m={m} old_us={to:.2f} new_us={tn:.2f} diff={100*(tn-to)/to:+.1f}%", flush=True)
