# GB10: forced CP time with stock vs GB10-as-non-HBM helper (chunk length can change).
import torch
from flashinfer.gdn_prefill import chunk_gated_delta_rule as f
import flashinfer.gdn_kernels.delta_rule_dsl.varlen_helper as vh
torch.manual_seed(0); dev = "cuda"; D = 128
stock = vh.is_gddr_device_host
patched = lambda n: stock(n) or "gb10" in n.lower()
def t(call, iters=30):
    call(); torch.cuda.synchronize()
    for _ in range(3): call()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); ts = []
    for _ in range(iters):
        e0.record(); call(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1) * 1e3)
    ts.sort(); return ts[len(ts) // 2]
for HQK, HV in [(4, 8), (8, 8)]:
    for T in [2048, 4096, 8192, 16384]:
        q = torch.randn(T, HQK, D, device=dev, dtype=torch.bfloat16)
        k = torch.nn.functional.normalize(torch.randn(T, HQK, D, device=dev), dim=-1).bfloat16()
        v = torch.randn(T, HV, D, device=dev, dtype=torch.bfloat16)
        g = torch.rand(T, HV, device=dev).mul(0.1).add(0.9); b = torch.rand(T, HV, device=dev)
        st = torch.zeros(1, HV, D, D, device=dev); cu = torch.tensor([0, T], device=dev, dtype=torch.int32)
        res = []
        for fn in (stock, patched, stock, patched):  # A/B/A/B
            vh.is_gddr_device_host = fn
            res.append(t(lambda: f(q, k, v, g=g, beta=b, initial_state=st, output_final_state=True,
                                   cu_seqlens=cu, use_cp="auto", backend="flashinfer")))
        vh.is_gddr_device_host = stock
        print(f"HQK={HQK} HV={HV} T={T:6d} auto(CP) stock {res[0]:7.1f}/{res[2]:7.1f}  gb10-fix {res[1]:7.1f}/{res[3]:7.1f} us", flush=True)
