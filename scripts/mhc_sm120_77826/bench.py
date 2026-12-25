# #77826 on GB10: DSv4.1 shifted-mHC boundary, TileLang (main) vs dsv41_mhc_shifted_post_pre_sm120.
# H=5120, hc 4, sinkhorn 20. CUDA graph, 100 replays x 5, median, us per boundary.
# cold: 40 boundaries per graph, own fn (~2 MB each) and own activations, so all comes from DRAM.
# warm: 1 boundary per graph, replayed.
import os, statistics, sys, torch
torch.ops.load_library(os.environ["OP_SO"])
from vllm import _custom_ops as ops
from vllm.model_executor.kernels.mhc.tilelang import mhc_fused_post_pre_delayed_tilelang as tile
nat = ops.dsv41_mhc_shifted_post_pre_sm120
H = 5120
MS = [int(x) for x in os.environ.get("MS", "1,3,4,6,12,24,32,48,64,96,128").split(",")]
def mk(T, seed, g):
    r = lambda *s, dt=torch.float32: torch.rand(*s, device="cuda", dtype=dt, generator=g)
    n = lambda *s, dt=torch.float32: torch.randn(*s, device="cuda", dtype=dt, generator=g)
    comb = r(T, 4, 4); comb = comb / comb.sum(-1, keepdim=True)
    return (n(T, H, dt=torch.bfloat16), n(T, 4, H, dt=torch.bfloat16), r(T, 4, 1), comb), dict(pre_mix=r(T, 4))
def timed(fn):
    fn(); torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()): fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr): fn()
    for _ in range(10): gr.replay()
    out = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(100): gr.replay()
        b.record(); torch.cuda.synchronize(); out.append(a.elapsed_time(b) * 10)
    return statistics.median(out)
@torch.inference_mode()
def main():
    order = sys.argv[1].split(","); F = {"tile": tile, "native": nat}
    g = torch.Generator("cuda").manual_seed(0); N = 40
    W = [(torch.randn(24, 4 * H, device="cuda", generator=g) * .01, torch.randn(3, device="cuda", generator=g) * .1,
          torch.randn(24, device="cuda", generator=g) * .1, torch.ones(H, device="cuda", dtype=torch.bfloat16)) for _ in range(N)]
    print(torch.cuda.get_device_name(), torch.__version__, sys.version.split()[0], order)
    print("T,cold_tile,cold_native,speedup,warm_tile,warm_native,speedup")
    for T in MS:
        A = [mk(T, i, g) for i in range(N)]; t = {}
        def call(f, i):
            a, k = A[i]; fn, s, b, nw = W[i]
            return f(*a, fn, s, b, 1e-6, 1e-6, 1e-6, 2.0, 20, norm_weight=nw, norm_eps=1e-6, **k)
        for o in order:
            f = F[o]
            t[o, "c"] = timed(lambda: [call(f, i) for i in range(N)]) / N
            t[o, "w"] = timed(lambda: call(f, 0))
        c, d, w, x = t["tile", "c"], t["native", "c"], t["tile", "w"], t["native", "w"]
        print(f"{T},{c:.2f},{d:.2f},{c/d:.2f},{w:.2f},{x:.2f},{w/x:.2f}", flush=True)
main()
