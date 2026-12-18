# ll_fp32w router GEMM vs main's Tier 7 F.linear(x.float(), w) on GB10. CUDA graph, 200 calls, median of 7.
import torch, torch.nn.functional as F
from vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w import LL_FP32W_GEMM_KERNEL as K_
torch.manual_seed(0)
SHAPES = [("DS-V2-Lite", 2048, 64), ("MiniMax-M2", 3072, 256), ("ML5-Nano", 3072, 512), ("GLM-4.5-Air", 4096, 128),
          ("GLM-4.5", 5120, 160), ("GLM-5-128", 6144, 128), ("GLM-5", 6144, 256), ("DS-V3/R1", 7168, 256), ("Kimi-K2", 7168, 384)]
MS = [1, 2, 4, 8, 12, 16, 24, 32]
def gtime(fn, calls=200):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(20): fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls): fn()
    g.replay(); torch.cuda.synchronize()
    out = []
    for _ in range(7):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1000 / calls)
    return sorted(out)[3]
for adt in (torch.bfloat16, torch.float32):
    print(f"## act {adt}")
    print("model K N M base_us ll_us speedup maxabs")
    for name, Kd, N in SHAPES:
        w = torch.randn(N, Kd, dtype=torch.float32, device="cuda") * 0.02
        for M in MS:
            x = torch.randn(M, Kd, dtype=adt, device="cuda")
            ref = F.linear(x.float(), w)
            y = K_(x, w)
            err = (y - ref).abs().max().item()
            tb = gtime(lambda: F.linear(x.float(), w)); tl = gtime(lambda: K_(x, w))
            print(f"{name} {Kd} {N} {M} {tb:.2f} {tl:.2f} {tb/tl:.2f} {err:.1e}", flush=True)
