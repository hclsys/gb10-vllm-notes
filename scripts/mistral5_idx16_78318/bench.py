# vllm#78318: contiguous FP8 MQA logits, 4 live heads padded to 32 vs first 16 columns (packing included). dim 128, fp32 out.
import statistics, torch
import vllm.third_party.deep_gemm as dg
from vllm.platforms import current_platform as p
print('#', torch.cuda.get_device_name(), dg.get_num_sms(), torch.__version__, 'exact120', p.is_device_capability(120), 'family120', p.is_device_capability_family(120), flush=True)
D = 128
def bench(N):
    torch.manual_seed(N)
    M = min(2**27 // N, 7040); M -= M % 8
    f8 = torch.float8_e4m3fn
    k = torch.randn(N, D, device='cuda'); ks = k.abs().amax(-1).clamp_min(1e-4) / 448.
    k = (k / ks[:, None]).to(f8)
    q = torch.randn(M, 32, D, device='cuda'); q[:, 4:] = 0; q = (q * 100).to(f8)
    w = torch.randn(M, 32, device='cuda'); w[:, 4:] = 0
    s = torch.zeros(M, dtype=torch.int32, device='cuda')
    e = torch.arange(N - M + 1, N + 1, dtype=torch.int32, device='cuda') if N > M else torch.full((M,), N, dtype=torch.int32, device='cuda')
    def h32(): return dg.fp8_fp4_mqa_logits((q, None), (k, ks), w, s, e, N)
    def h16(): return dg.fp8_fp4_mqa_logits((q[:, :16].contiguous(), None), (k, ks), w[:, :16].contiguous(), s, e, N)
    a = h32().clone(); b = h16()
    mask = torch.arange(N, device='cuda')[None] < e[:, None]
    diff = max(((a[i:i+64] - b[i:i+64]).abs() * mask[i:i+64]).max().item() for i in range(0, M, 64))
    top = a[:, :].masked_fill(~mask, 0).abs().max().item()
    same = all(torch.equal(a[i:i+64][mask[i:i+64]], b[i:i+64][mask[i:i+64]]) for i in range(0, M, 64))
    del a, b, mask
    def t(f, reps):
        r = []
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        f(); torch.cuda.synchronize()
        for _ in range(reps):
            st.record(); f(); en.record(); en.synchronize(); r.append(st.elapsed_time(en))
        return statistics.median(r)
    x = [t(h32, 9), t(h16, 9), t(h16, 9), t(h32, 9)]
    A, B = (x[0] + x[3]) / 2, (x[1] + x[2]) / 2
    print(f'N={N} M={M} h32={x[0]:.2f}/{x[3]:.2f} ms h16={x[1]:.2f}/{x[2]:.2f} ms change={100*(B/A-1):+.1f}% ' + ('bitwise' if same else f'maxdiff={diff:.2e} of {top:.2e}'), flush=True)
for N in (8192, 16384, 32768, 65536, 131072, 190080, 253440): bench(N)
