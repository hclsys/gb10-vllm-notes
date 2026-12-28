# vllm#78318 follow-up: few query rows, where the copies could cost more than they save. Same setup as bench.py.
import statistics, torch
import vllm.third_party.deep_gemm as dg
print('#', torch.cuda.get_device_name(), dg.get_num_sms(), torch.__version__, flush=True)
D = 128; f8 = torch.float8_e4m3fn
def bench(N, M):
    torch.manual_seed(N + M)
    k = torch.randn(N, D, device='cuda'); ks = k.abs().amax(-1).clamp_min(1e-4) / 448.; k = (k / ks[:, None]).to(f8)
    q = torch.randn(M, 32, D, device='cuda'); q[:, 4:] = 0; q = (q * 100).to(f8)
    w = torch.randn(M, 32, device='cuda'); w[:, 4:] = 0
    s = torch.zeros(M, dtype=torch.int32, device='cuda'); e = torch.arange(N - M + 1, N + 1, dtype=torch.int32, device='cuda')
    h32 = lambda: dg.fp8_fp4_mqa_logits((q, None), (k, ks), w, s, e, N)
    h16 = lambda: dg.fp8_fp4_mqa_logits((q[:, :16].contiguous(), None), (k, ks), w[:, :16].contiguous(), s, e, N)
    a, b = h32().clone(), h16().clone(); m = torch.arange(N, device='cuda')[None] < e[:, None]
    same = torch.equal(a[m], b[m]); del a, b, m
    def t(f, inner=10):
        r = []; st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(5): f()
        torch.cuda.synchronize()
        for _ in range(15):
            st.record()
            for _ in range(inner): f()
            en.record(); en.synchronize(); r.append(st.elapsed_time(en) * 1000 / inner)
        return statistics.median(r)
    x = [t(h32), t(h16), t(h16), t(h32)]; A, B = (x[0] + x[3]) / 2, (x[1] + x[2]) / 2
    print(f'N={N} M={M} h32={x[0]:.1f}/{x[3]:.1f} us h16={x[1]:.1f}/{x[2]:.1f} us change={100*(B/A-1):+.1f}% {"bitwise" if same else "DIFF"}', flush=True)
for N in (4096, 32768, 131072):
    for M in (1, 8, 32, 128, 512): bench(N, M)
