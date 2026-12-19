# GB10: what use_cp="auto" picks for GDN prefill, stock vs GB10 counted as non-HBM.
# Prints pick and median time for auto, forced regular, forced CP.
import sys, torch
import flashinfer
from flashinfer.gdn_prefill import chunk_gated_delta_rule as f
import flashinfer.gdn_kernels.delta_rule_dsl.varlen_helper as vh
torch.manual_seed(0)
dev = "cuda"; D = 128
stock = vh.is_gddr_device_host
def patched(name):
    return stock(name) or "gb10" in name.lower()
print(flashinfer.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability(),
      "SMs", torch.cuda.get_device_properties(0).multi_processor_count)
def inputs(N, T, HQK, HV):
    tot = N * T
    q = torch.randn(tot, HQK, D, device=dev, dtype=torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(tot, HQK, D, device=dev), dim=-1).bfloat16()
    v = torch.randn(tot, HV, D, device=dev, dtype=torch.bfloat16)
    g = torch.rand(tot, HV, device=dev).mul(0.1).add(0.9)
    b = torch.rand(tot, HV, device=dev)
    st = torch.zeros(N, HV, D, D, device=dev)
    cu = torch.arange(0, tot + 1, T, device=dev, dtype=torch.int32)
    return q, k, v, g, b, st, cu
def t(call, iters=20):
    call(); torch.cuda.synchronize()
    for _ in range(3): call()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); ts = []
    for _ in range(iters):
        e0.record(); call(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort(); return ts[len(ts) // 2]
def picks(N, HV):
    out = []
    for fn in (stock, patched):
        vh.is_gddr_device_host = fn
        out.append(vh.should_use_cp_host(N * HV, 48, torch.cuda.get_device_name(), torch.cuda.get_device_capability()))
    vh.is_gddr_device_host = stock
    return out
for N, HQK, HV in [(1, 16, 16), (1, 16, 32), (1, 4, 8), (1, 8, 8), (2, 16, 16), (2, 4, 8), (4, 4, 8)]:
    ps, pp = picks(N, HV)
    for T in [2048, 4096, 8192, 16384]:
        q, k, v, g, b, st, cu = inputs(N, T, HQK, HV)
        mk = lambda cp: (lambda: f(q, k, v, g=g, beta=b, initial_state=st, output_final_state=True,
                                   cu_seqlens=cu, use_cp=cp, backend="flashinfer"))
        r, c = t(mk(False)), t(mk(True))
        print(f"seqs={N} HQK={HQK:2d} HV={HV:2d} T/seq={T:6d}  regular {r:8.1f}  cp {c:8.1f}  cp/reg {c/r:4.2f}"
              f"  auto stock={'cp' if ps else 'reg'} gb10-fix={'cp' if pp else 'reg'}", flush=True)
