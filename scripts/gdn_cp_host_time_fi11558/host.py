"""Host time per GDN prefill call, queued behind a busy GPU so the CPU never waits for it.
argv: label  k_heads  v_heads  T"""
import sys, time, statistics as S, torch, flashinfer
from flashinfer.gdn_prefill import chunk_gated_delta_rule as f
tag, HK, HV, T = sys.argv[1], *map(int, sys.argv[2:5]); D = 128; dev = "cuda"
torch.manual_seed(0)
M = torch.randn(12288, 12288, device=dev)
buf = torch.empty_like(M)
def busy(n):
    for _ in range(n): torch.mm(M, M, out=buf)
Tm = T + 64
q = torch.randn(Tm, HK, D, device=dev).bfloat16()
k = torch.nn.functional.normalize(torch.randn(Tm, HK, D, device=dev), dim=-1).bfloat16()
v = torch.randn(Tm, HV, D, device=dev).bfloat16()
g = torch.rand(Tm, HV, device=dev).mul(0.1).add(0.9); b = torch.rand(Tm, HV, device=dev)
st = torch.zeros(1, HV, D, D, device=dev)
cus = {t: torch.tensor([0, t], device=dev, dtype=torch.int32) for t in range(T, Tm + 1)}
def call(t, cp):
    return f(q[:t], k[:t], v[:t], g=g[:t], beta=b[:t], initial_state=st, output_final_state=True,
             cu_seqlens=cus[t], use_cp=cp, backend="flashinfer")
def host(lens, cp):
    torch.cuda.synchronize(); busy(4); e = torch.cuda.Event(); e.record(); r = []
    for t in lens:
        a = time.perf_counter(); o = call(t, cp); r.append((time.perf_counter() - a) * 1e6)
    late = e.query()
    torch.cuda.synchronize()
    return r, late
for cp in (False, True):
    call(T, cp); call(T + 1, cp); torch.cuda.synchronize()
    same = []; bad = 0
    for _ in range(10):
        r, late = host([T] * 21, cp); same += r[1:]; bad += late
    new = []
    for i in range(3):
        r, late = host(range(T + 2 + 20 * i, T + 22 + 20 * i), cp); new += r[1:]; bad += late
    print(f"{tag} k{HK} v{HV} T={T} cp={cp}: same length {S.median(same):6.1f} us   new length every call {S.median(new):6.1f} us   gpu_idle_rounds={bad}", flush=True)
