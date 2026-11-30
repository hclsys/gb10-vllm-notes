# 16-20 MiB B cutoff sweep for #69595 (50015234): whole vs split (slice max(1024 rows, 8 MiB of A)), M=8192 and 4096.
import torch
from vllm import _custom_ops as ops
from flashinfer.autotuner import autotune
from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm
torch.manual_seed(0); dev = "cuda"; MiB = 1 << 20
def bench(fn, iters=6):
    fn(); torch.cuda.synchronize(); best = 1e9
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); best = min(best, s.elapsed_time(e))
    return best
def slice_rows(row_bytes, align):
    return (max(1024, (8 * MiB) // row_bytes) // align) * align
Bs = [14, 16, 17, 18, 20, 22]
Ms = [4096, 8192]
for K in [3072, 4096, 8192]:
    for Bm in Bs:
        N = (Bm * MiB // K) // 128 * 128
        b = (torch.randn(N, K, device=dev) / 4).to(torch.float8_e4m3fn).t(); sb = torch.rand(1, N, device=dev) + 0.5
        for M in Ms:
            a = (torch.randn(M, K, device=dev) / 4).to(torch.float8_e4m3fn); sa = torch.rand(M, 1, device=dev) + 0.5
            fl = 2 * M * N * K / 1e9; c = slice_rows(K, 1)
            w = fl / bench(lambda: ops.cutlass_scaled_mm(a, b, sa, sb, torch.bfloat16))
            s = fl / bench(lambda: [ops.cutlass_scaled_mm(a[i:i+c], b, sa[i:i+c], sb, torch.bfloat16) for i in range(0, M, c)])
            print(f"FP8 K{K} N{N} B={N*K/MiB:.1f}MiB M{M} whole {w:.0f} split {s:.0f}", flush=True)
        del b
def quant(x, gs): return ops.scaled_fp4_quant(x, gs, is_sf_swizzled_layout=True)
for K in [5120, 8704, 17408]:
    for Bm in Bs:
        N = (Bm * MiB * 2 // K) // 128 * 128
        wt = torch.randn(N, K, dtype=torch.bfloat16, device=dev); bgs = (448 * 6 / wt.abs().max()).float(); b, bsf = quant(wt, bgs); del wt
        for M in Ms:
            x = torch.randn(M, K, dtype=torch.bfloat16, device=dev); ags = (448 * 6 / x.abs().max()).float(); alpha = (1 / (ags * bgs)).float()
            a, asf = quant(x, ags)
            mm = lambda a, s: flashinfer_scaled_fp4_mm(a, b, s, bsf, alpha, torch.bfloat16, backend="cutlass")
            with autotune(True): mm(a, asf)
            fl = 2 * M * N * K / 1e9; c = slice_rows(K // 2, 128)
            w = fl / bench(lambda: mm(a, asf))
            parts = [quant(x[i:i+c].contiguous(), ags) for i in range(0, M, c)]
            with autotune(True): mm(*parts[0])
            s = fl / bench(lambda: [mm(p, q) for p, q in parts])
            print(f"NVFP4 K{K} N{N} B={N*K/2/MiB:.1f}MiB M{M} whole {w:.0f} split {s:.0f}", flush=True)
        del b
