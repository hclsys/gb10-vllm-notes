# GB10: #71924 launch (BLOCK_M=32, 4 warps) vs main launch, head 256, fp8 per-tensor KV, bf16 q.
import statistics, torch
from vllm.platforms import current_platform
from vllm.utils.math_utils import next_power_of_2
from vllm.v1.attention.ops.triton_unified_attention import unified_attention, MAX_3D_QUERY_LEN
from vllm.v1.kv_cache_interface import KVQuantMode
FP8 = current_platform.fp8_dtype()
orig = current_platform.is_device_capability_family
WIDEN = {"on": False}
def patched(cap):
    if cap == 120:
        return WIDEN["on"]
    return orig(cap)
current_platform.is_device_capability_family = patched
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
torch.set_default_device("cuda")
BS = 16; HS = 256
def run(qlen, kvlen, nq, nkv):
    torch.manual_seed(0)
    q = torch.randn(qlen, nq, HS, dtype=torch.bfloat16)
    nb = (kvlen + BS - 1) // BS + 8
    kc = (torch.randn(nb, BS, nkv, HS, dtype=torch.bfloat16) / 0.5).to(FP8)
    vc = (torch.randn(nb, BS, nkv, HS, dtype=torch.bfloat16) / 0.25).to(FP8)
    kd = torch.full((1, nkv), 0.5); vd = torch.full((1, nkv), 0.25)
    cu = torch.tensor([0, qlen], dtype=torch.int32); kl = torch.tensor([kvlen], dtype=torch.int32)
    bt = torch.randperm(nb, dtype=torch.int32)[: (kvlen + BS - 1) // BS][None].contiguous()
    thr = 1; rows = thr * (qlen if qlen <= MAX_3D_QUERY_LEN else 1); hp = next_power_of_2(HS)
    so = torch.empty(rows, nq, 16, hp); sm = torch.empty(rows, nq, 16); se = torch.empty(rows, nq, 16)
    qs = torch.tensor(0.75, dtype=torch.float32); qq = (q / qs).to(FP8)
    def call(out):
        unified_attention(q=qq, k=kc, v=vc, out=out, cu_seqlens_q=cu, seqused_k=kl, max_seqlen_q=qlen,
            max_seqlen_k=kvlen, softmax_scale=HS**-0.5, causal=True, window_size=(-1, -1), block_table=bt,
            softcap=0, q_descale=qs, k_descale=kd, v_descale=vd, seq_threshold_3D=thr,
            num_par_softmax_segments=16, softmax_segm_output=so, softmax_segm_max=sm, softmax_segm_expsum=se,
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR)
    res = {}; outs = {}
    for arm in ["main", "pr_family", "main", "pr_family"]:  # A/B/A/B
        WIDEN["on"] = arm == "pr_family"
        out = torch.empty_like(q)
        for _ in range(3): call(out)
        torch.cuda.synchronize()
        s, e = torch.cuda.Event(True), torch.cuda.Event(True); r = []
        for _ in range(5):
            s.record()
            for _ in range(10): call(out)
            e.record(); torch.cuda.synchronize(); r.append(s.elapsed_time(e) * 100)
        res.setdefault(arm, []).append(statistics.median(r)); outs[arm] = out.clone()
    d = (outs["main"].float() - outs["pr_family"].float()).abs().max().item()
    m = min(res["main"]); p = min(res["pr_family"])
    print(f"q={qlen:5d} kv={kvlen:6d} {nq:2d}q/{nkv}kv  main {m:8.1f} us  family {p:8.1f} us  x{m/p:.2f}  "
          f"A-drift {abs(res['main'][0]-res['main'][1])/m*100:.1f}%  maxdiff {d}")
for qlen, kvlen in [(512, 8192), (2048, 16384)]:
    for nq, nkv in [(1, 1), (2, 2), (4, 1), (6, 1), (8, 1), (8, 2), (16, 1), (16, 4), (24, 3)]:
        run(qlen, kvlen, nq, nkv)
