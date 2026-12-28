# vllm#78359 on GB10, FP8 batch invariant, M > 256: 64x64 (main) vs 128x128, pr = the PR's cutoff.
# FP8 per-tensor, bf16 out, no bias. CUDA graph, 5 x ~40 ms, median, tiles run forward then backward.
# Each pass walks >= 96 MiB of weights so B comes from DRAM, not the 24 MiB L2.
import statistics, subprocess, sys, torch
import ctypes; ctypes.CDLL("libcuda.so.1", mode=ctypes.RTLD_GLOBAL)
torch.ops.load_library("./tiles.so")
mm = torch.ops.tiles77091.mm
NAMES = ["16x32", "16x64", "32x32", "32x64", "64x64", "64x128", "128x128", "256x128"]
SMS = torch.cuda.get_device_properties(0).multi_processor_count
cd = lambda a, b: -(-a // b)
def main_rule(M, N):
    return 4
def pr_rule(M, N):
    if M <= 256: return 1 if M <= 16 else 3 if M <= 32 else 4  # 78359
    if M > 256: return 4 if M * N <= 1024 * 6144 else 6  # 78359
    if M > 256:
        w128 = cd(cd(M, 128) * cd(N, 128), SMS); w256 = cd(cd(M, 256) * cd(N, 128), SMS)
        return 7 if 11 * w256 < 6 * w128 else 6
    ctas = lambda m, n: cd(M, m) * cd(N, n)
    waves = lambda m, n: cd(ctas(m, n), SMS)
    dense = lambda c: c <= SMS or c % SMS == 0 or 2 * (c % SMS) >= SMS
    if M <= 16:
        c = ctas(16, 32)
        return 0 if 2 * c <= SMS or (c > SMS and dense(c)) else 1
    if 4 * cd(N, 64) <= SMS and ctas(32, 32) <= SMS: return 2
    if M <= 32: return 3
    if M <= 64: return 3 if waves(32, 64) <= waves(64, 64) else 4
    if 11 * waves(64, 128) < 6 * waves(64, 64) and (M > 128 or not dense(ctas(64, 64))): return 5
    return 4
def ev(g, n):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(n): g.replay()
    b.record(); torch.cuda.synchronize()
    return a.elapsed_time(b) * 1e3 / n
def graph(fn):
    fn(); torch.cuda.synchronize(); g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g
def temp():
    return int(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"]))
SHAPES = [(1024, 4096), (4096, 4096), (6144, 4096), (24576, 4096), (4096, 12288), (14336, 5120)]
SM = [1, 4, 8, 16, 17, 32]
LM = []
sa = torch.tensor([0.01], device="cuda"); sb = torch.tensor([0.01], device="cuda")
print(torch.cuda.get_device_name(), SMS, "SMs", torch.__version__)
print("N,K,M,main,pr,main_us,pr_us,pr/main,best,best/main,bitwise," + ",".join(NAMES), flush=True)
peak = 0
for N, K in SHAPES:
    copies = max(1, cd(96 * 2**20, N * K))
    B = [torch.randint(0, 0x78, (N, K), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn).t() for _ in range(copies)]
    for M in SM + LM:
        if M >= 4096 and N * K > 60e6: continue
        a = torch.randint(0, 0x78, (M, K), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        out = torch.empty(M, N, dtype=torch.bfloat16, device="cuda")
        cfgs = [1, 3, 4]  # 16x64, 32x64, 64x64 (main, batch invariant)
        gs = {c: graph(lambda c=c: [mm(out, a, b, sa, sb, c) for b in B]) for c in cfgs}
        n = {c: max(3, int(40e3 / ev(gs[c], 5))) for c in cfgs}
        s = {c: [] for c in cfgs}
        for order in (cfgs, cfgs[::-1]):
            for c in order: s[c] += [ev(gs[c], n[c]) for _ in range(5)]
        t = {c: statistics.median(s[c]) / copies for c in cfgs}
        m, p, best = main_rule(M, N), pr_rule(M, N), min(t, key=t.get)
        outs = []
        for c in (m, 1, 3):
            out.zero_(); mm(out, a, B[0], sa, sb, c); outs.append(out.clone())
        eq = torch.equal(outs[0], outs[1]) and torch.equal(outs[0], outs[2])
        print(f"{N},{K},{M},{NAMES[m]},{NAMES[p]},{t[m]:.1f},{t[p]:.1f},{t[p]/t[m]:.3f},{NAMES[best]},{t[best]/t[m]:.3f},{eq}," + ",".join(f"{t[c]:.1f}" if c in t else "" for c in range(8)), flush=True)
        T = temp(); peak = max(peak, T)
        if T >= 88: sys.exit(f"hot {T}")
        del gs, a, out, outs
    del B; torch.cuda.empty_cache()
print("peak", peak)
