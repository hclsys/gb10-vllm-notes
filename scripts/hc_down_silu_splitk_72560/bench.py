import sys, statistics, torch
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import HcDownSiluGemm, _SM100F_TUNED_SPLITK
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_silu

SM120 = {**{m: (2, 5, 8) for m in range(5, 17)}, **{m: (2, 4, 16) for m in range(17, 49)}}
rank, hc, K = map(int, sys.argv[1:4])
MS = [5, 8, 16, 17, 24, 32, 33, 40, 48]
PLANS = [(s, st, tn) for s in (2, 4, 6) for st in (4, 5) for tn in (8, 16)]
NW, REP, ROUNDS = 40, 20, 7
N = rank + hc
torch.manual_seed(0)
g = HcDownSiluGemm(rank, hc, K)
ws = [torch.randn(N, K, dtype=torch.bfloat16, device="cuda") for _ in range(NW)]
bad = set()
for p in PLANS:
    try:
        g.compile(("mma", *p))
    except Exception as e:
        print("COMPILE_FAIL", p, type(e).__name__, str(e)[:120]); bad.add(p)
PLANS = [p for p in PLANS if p not in bad]

def graph_for(fn, x):
    outs = [torch.empty(x.shape[0], N, dtype=torch.bfloat16, device="cuda") for _ in range(NW)]
    for i in range(NW): fn(x, ws[i], outs[i])
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        for i in range(NW): fn(x, ws[i], outs[i])
    return gr, outs

def t_us(gr):
    for _ in range(3): gr.replay()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(REP): gr.replay()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000 / (REP * NW)

def mk_plan(p):
    k = g._compiled[("mma", *p)]
    return lambda x, w, o: k(x, w, o)

def unfused(x, w, o):
    d = torch.mm(x, w.t())
    o[:, :rank] = hc_silu(d[:, :rank].contiguous(), hc)
    o[:, rank:] = d[:, rank:]

print(f"shape rank={rank} hc={hc} K={K} dev={torch.cuda.get_device_name()} cc={torch.cuda.get_device_capability()}")
for m in MS:
    x = torch.randn(m, K, dtype=torch.bfloat16, device="cuda")
    ref = torch.mm(x.float(), ws[0].float().t())
    arms = {p: graph_for(mk_plan(p), x) for p in PLANS}
    arms["cublas"] = graph_for(unfused, x)
    # correctness of every plan vs fp32 ref (bf16 tolerance)
    for p in PLANS:
        o = arms[p][1][0].float()
        lo = torch.nn.functional.silu(ref[:, :rank].bfloat16().float() / hc)
        err = max((o[:, :rank] - lo).abs().max().item(), (o[:, rank:] - ref[:, rank:]).abs().max().item() / max(1.0, ref[:, rank:].abs().max().item()))
        if err > 0.5: print("BAD", m, p, err)
    res = {k: [] for k in arms}
    for r in range(ROUNDS):
        order = list(arms) if r % 2 == 0 else list(arms)[::-1]
        for k in order: res[k].append(t_us(arms[k][0]))
    med = {k: statistics.median(v) for k, v in res.items()}
    a, b = _SM100F_TUNED_SPLITK[m], SM120[m]
    best = min(PLANS, key=lambda p: med[p])
    print(f"M={m:2d} sm100f{a}={med[a]:.2f} sm120{b}={med[b]:.2f} cublas={med['cublas']:.2f} best{best}={med[best]:.2f}", flush=True)
    del arms
