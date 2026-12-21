"""#75970 on GB10: DeepGEMM paged MQA logits (indexer decode), native (B, next_n) vs flattened
(B * next_n, 1) as vLLM main does on SM12x for next_n > 2. FP8, page 64, head_dim 128, fp32 logits.
hot: CUDA graph of 10 calls, median of 11 replays. cold: 64 MiB L2 flush before each call, median of 15."""
import statistics, sys, torch
sys.path.insert(0, "tests/kernels/attention")
from test_deepgemm_attention import kv_cache_cast_to_fp8
from vllm.utils.deep_gemm import (fp8_fp4_paged_mqa_logits, get_num_sms, get_paged_mqa_logits_metadata,
                                  mqa_logits_mx_inputs, native_next_n_supported)

D_IDX, BS = 128, 64
flush = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")

def hot(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2): fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10): fn()
    g.replay(); torch.cuda.synchronize(); ts = []
    for _ in range(11):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 100)
    return statistics.median(ts)

def cold(fn):
    ts = []
    for _ in range(15):
        flush.zero_(); a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b) * 1000)
    return statistics.median(ts)

def case(B, ctx, H, next_n):
    torch.manual_seed(0)
    max_len = ctx
    nblk_per = ctx // BS
    num_blocks = B * nblk_per
    q = torch.randn(B, next_n, H, D_IDX, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    kv = kv_cache_cast_to_fp8(torch.randn(num_blocks, BS, 1, D_IDX, device="cuda", dtype=torch.bfloat16))
    w = torch.randn(B * next_n, H, device="cuda", dtype=torch.float32)
    bt = torch.randperm(num_blocks, device="cuda", dtype=torch.int32).view(B, nblk_per)
    cl = torch.full((B,), ctx, device="cuda", dtype=torch.int32)
    cl2 = (cl[:, None] - next_n + 1 + torch.arange(next_n, device="cuda", dtype=torch.int32)).contiguous()
    qs, kw = mqa_logits_mx_inputs(q, None, w, torch.float32)
    # native
    md_n = get_paged_mqa_logits_metadata(cl2, BS, get_num_sms())
    f_n = lambda: fp8_fp4_paged_mqa_logits((q, qs), kv, kw, cl2, bt, md_n, max_len, logits_dtype=torch.float32)
    # flattened (vLLM _use_flattening): one Q row per request row
    qf = q.flatten(0, 1)[:, None]; qsf = None if qs is None else qs.flatten(0, 1)[:, None]
    clf = cl2.view(-1, 1).contiguous(); btf = bt.repeat_interleave(next_n, dim=0).contiguous()
    md_f = get_paged_mqa_logits_metadata(clf, BS, get_num_sms())
    f_f = lambda: fp8_fp4_paged_mqa_logits((qf, qsf), kv, kw, clf, btf, md_f, max_len, logits_dtype=torch.float32)
    on, of = f_n(), f_f()
    on = on.view(B * next_n, -1); of = of.view(B * next_n, -1)
    m = torch.isfinite(of)
    diff = (on[m] - of[m]).abs().max().item() if m.any() else float("nan")
    same_mask = bool(torch.equal(torch.isfinite(on), m))
    return hot(f_f), hot(f_n), cold(f_f), cold(f_n), diff, same_mask

print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), "SMs", get_num_sms(), torch.__version__)
print("native_next_n_supported:", {n: native_next_n_supported(n) for n in (3, 4, 5, 8)})
print("B, ctx, H, next_n | hot flat, native us | cold flat, native us | max|diff| finite-mask-equal")
tot = [0.0] * 4
for B, ctx in [(1, 4096), (4, 4096), (4, 16384), (16, 16384), (1, 131072), (4, 262144)]:
    for H in (32, 64):
        for nn in (3, 4, 5, 8):
            hf, hn, cf, cn, d, sm = case(B, ctx, H, nn)
            tot = [t + v for t, v in zip(tot, (hf, hn, cf, cn))]
            print(f"{B}, {ctx}, {H}, {nn} | {hf:8.2f} {hn:8.2f} x{hf/hn:4.2f} | {cf:8.1f} {cn:8.1f} x{cf/cn:4.2f} | {d:.1e} {sm}", flush=True)
print(f"sum hot flat {tot[0]:.1f} native {tot[1]:.1f} us x{tot[0]/tot[1]:.2f} | cold flat {tot[2]:.1f} native {tot[3]:.1f} us x{tot[2]/tot[3]:.2f}")
