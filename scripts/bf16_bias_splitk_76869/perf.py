# Cost of allow_bf16_reduced_precision_reduction=False on GB10. CUDA graph, 200 replays x 5, median.
# Layer copies so each pass reads >= 96 MiB (weights from DRAM, not L2).
import statistics, torch
import torch.nn.functional as F
SHAPES = [(1152, 896), (2048, 1536), (2560, 2048), (4608, 3584), (6144, 4096), (4096, 4096), (28672, 4096), (4096, 14336)]
MS = [1, 4, 16, 32, 64, 128, 512, 2048]
def t(fn):
    fn(); torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    for _ in range(10): g.replay()
    out = []
    for _ in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(200): g.replay()
        b.record(); torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / 200)
    return statistics.median(out)
print(torch.cuda.get_device_name(), torch.__version__)
print("N,K,M,bias,on_us,off_us,off_over_on")
for bias in (True, False):
    son = soff = 0.0
    for N, K in SHAPES:
        c = max(1, -(-96 * 2**20 // (N * K * 2)))
        Ws = [torch.randn(N, K, device="cuda").bfloat16() for _ in range(c)]
        bs = [torch.randn(N, device="cuda").bfloat16() if bias else None for _ in range(c)]
        for M in MS:
            x = torch.randn(M, K, device="cuda").bfloat16()
            def run():
                for W, b in zip(Ws, bs): F.linear(x, W, b)
            r = {}
            for red in (True, False):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = red
                r[red] = t(run) / c
            son += r[True]; soff += r[False]
            print(f"{N},{K},{M},{bias},{r[True]:.2f},{r[False]:.2f},{r[False]/r[True]:.3f}", flush=True)
        del Ws, bs; torch.cuda.empty_cache()
    print(f"sum bias={bias} on={son:.1f} off={soff:.1f} off/on={soff/son:.3f}")
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
