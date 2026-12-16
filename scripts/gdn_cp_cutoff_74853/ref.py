# Which GDN route is right on GB10? Naive fp32 recurrence vs FlashInfer regular / CP.
import sys, torch, flashinfer
from flashinfer.gdn_prefill import chunk_gated_delta_rule as f
torch.manual_seed(0); dev = "cuda"
T, H, D = int(sys.argv[1]), int(sys.argv[2]), 128
q = torch.randn(T, H, D, device=dev).bfloat16()
k = torch.nn.functional.normalize(torch.randn(T, H, D, device=dev), dim=-1).bfloat16()
v = torch.randn(T, H, D, device=dev).bfloat16()
g = torch.rand(T, H, device=dev).mul(0.1).add(0.9)
b = torch.rand(T, H, device=dev)
cu = torch.tensor([0, T], device=dev, dtype=torch.int32)
scale = D ** -0.5
# reference: h[K,V]; h = a*h; u = b*(v - h^T k); h += k u^T; o = scale * h^T q
h = torch.zeros(H, D, D, device=dev)
qf, kf, vf = q.float(), k.float(), v.float()
out = torch.empty(T, H, D, device=dev)
for t in range(T):
    h = h * g[t][:, None, None]
    u = b[t][:, None] * (vf[t] - torch.einsum("hkv,hk->hv", h, kf[t]))
    h = h + kf[t][:, :, None] * u[:, None, :]
    out[t] = scale * torch.einsum("hkv,hk->hv", h, qf[t])
mx = out.abs().max()
for cp in (False, True):
    o, s = f(q, k, v, g=g, beta=b, initial_state=torch.zeros(1, H, D, D, device=dev), output_final_state=True, cu_seqlens=cu, use_cp=cp, backend="flashinfer")
    sT = s[0].float()
    se = min((sT - h).abs().max().item(), (sT.transpose(-1, -2) - h).abs().max().item()) / h.abs().max().item()
    print(f"{flashinfer.__version__} T={T} H={H} use_cp={cp}: out rel err {((o.float()-out).abs().max()/mx).item():.2e}  state rel err {se:.2e}")
