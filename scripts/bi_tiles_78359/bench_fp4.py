# vllm#78359 on GB10, NVFP4, shipped kernels. VLLM_BATCH_INVARIANT=1 runs 256x128 (main), =0 runs 128x128 for M <= 128 (what the PR picks).
import hashlib, os, statistics, sys, torch
import vllm._custom_ops as ops
from tests.kernels.quantization.nvfp4_utils import get_nvfp4_global_scale
print("#", torch.cuda.get_device_name(), torch.__version__, "BI", os.environ["VLLM_BATCH_INVARIANT"], flush=True)
def ev(g, n):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n): g.replay()
    b.record(); torch.cuda.synchronize(); return a.elapsed_time(b) * 1e3 / n
dt = torch.bfloat16
for N, K in [(4096, 4096), (6144, 4096), (24576, 4096), (4096, 12288)]:
    torch.manual_seed(N + K)
    w = torch.randn(N, K, dtype=dt, device="cuda"); gb = get_nvfp4_global_scale(w); q, sf = ops.scaled_fp4_quant(w, gb); del w
    copies = max(1, -(-96 * 2**20 // (q.numel() + sf.numel()))); B = [(q.clone(), sf.clone()) for _ in range(copies)]
    x = torch.randn(256, K, dtype=dt, device="cuda"); ga = get_nvfp4_global_scale(x); al = 1.0 / (ga * gb)
    for M in (1, 16, 64, 128, 256):
        a, sa = ops.scaled_fp4_quant(x[:M], ga)
        f = lambda: [ops.cutlass_scaled_fp4_mm(a, b, sa, s, al, dt) for b, s in B][-1]
        y = f(); h = hashlib.sha1(y.view(torch.uint8).cpu().numpy().tobytes()).hexdigest()[:10]
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): f()
        n = max(3, int(40e3 / ev(g, 5))); t = statistics.median(ev(g, n) for _ in range(9)) / copies
        print(f"{N},{K},{M},{t:.1f},{h}", flush=True); del g
    del B, q, sf; torch.cuda.empty_cache()
