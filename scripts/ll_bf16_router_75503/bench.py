# ll_bf16 router GEMM on GB10: split-K (6,4) vs (2,4) (+1,3,4) vs cuBLAS. CUDA graph, 200 replays.
import torch
import vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 as L
torch.manual_seed(0)
SHAPES = [(2048, 128), (2048, 256), (2880, 128), (4096, 256), (6144, 256), (7168, 256), (7168, 384), (5120, 384)]
MS = [1, 2, 4, 5, 8, 16, 32]
SKS = [(6, 4), (2, 4), (1, 4), (3, 4), (4, 4)]

def gtime(fn, reps=200):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(10): fn()
    for _ in range(3): g.replay()
    out = []
    for _ in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(reps // 10): g.replay()
        b.record(); torch.cuda.synchronize(); out.append(a.elapsed_time(b) * 1000 / reps)
    return sorted(out)[2]

print("K N M cublas " + " ".join(f"sk{s}" for s, _ in SKS) + " maxrel")
tot = {"cublas": 0.0, **{s: 0.0 for s, _ in SKS}}
for K, N in SHAPES:
    w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.02
    for M in MS:
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        ref = torch.mm(x, w.t(), out_dtype=torch.float32)
        tc = gtime(lambda: torch.mm(x, w.t(), out_dtype=torch.float32))
        row, mr = [], 0.0
        for sk in SKS:
            L._arch_tuned_configs = (lambda sk=sk: ({}, {}, sk))
            y = L.ll_bf16_gemm(x, w)
            mr = max(mr, ((y - ref).abs().max() / ref.abs().max()).item())
            t = gtime(lambda: L.ll_bf16_gemm(x, w)); row.append(t); tot[sk[0]] += t
        tot["cublas"] += tc
        print(f"{K} {N} {M} {tc:.2f} " + " ".join(f"{t:.2f}" for t in row) + f" {mr:.1e}", flush=True)
print("SUM", {k: round(v, 1) for k, v in tot.items()})
