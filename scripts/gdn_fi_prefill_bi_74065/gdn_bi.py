import torch, torch.nn.functional as F
from flashinfer.gdn_prefill import chunk_gated_delta_rule as fi
torch.manual_seed(0)
H, Dh, dev = 16, 128, "cuda"
def mk(L):
    q = F.normalize(torch.randn(L, H, Dh, device=dev), dim=-1).bfloat16()
    k = F.normalize(torch.randn(L, H, Dh, device=dev), dim=-1).bfloat16()
    v = torch.randn(L, H, Dh, device=dev).bfloat16()
    g = torch.exp(-torch.rand(L, H, device=dev) * 0.1).float()
    b = torch.sigmoid(torch.randn(L, H, device=dev)).float()
    return q, k, v, g, b
def run(seqs, use_cp):
    q, k, v, g, b = [torch.cat([s[i] for s in seqs]) for i in range(5)]
    lens = [s[0].shape[0] for s in seqs]
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=dev, dtype=torch.int32)
    st = torch.zeros(len(seqs), H, Dh, Dh, device=dev, dtype=torch.float32)
    o, fs = fi(q=q, k=k, v=v, g=g, beta=b, initial_state=st, output_final_state=True,
               cu_seqlens=cu, use_cp=use_cp, backend="flashinfer")
    torch.cuda.synchronize()
    return o, fs, cu
A = mk(9000)
others = [mk(int(L)) for L in torch.randint(500, 3000, (9,))]
o1, s1, _ = run([A], False)
o1b, s1b, _ = run([A], False)
pos = 3
batch = others[:pos] + [A] + others[pos:]
o2, s2, cu = run(batch, False)
oA2 = o2[cu[pos]:cu[pos+1]]; sA2 = s2[pos]
def d(a, b):
    n = (a != b).sum().item(); return f"{n}/{a.numel()} diff, max abs {(a.float()-b.float()).abs().max().item():.3e}"
print("sm", torch.cuda.get_device_capability(), "SMs", torch.cuda.get_device_properties(0).multi_processor_count)
print("alone x2, no CP   out:", d(o1, o1b), "| state:", d(s1, s1b))
print("alone vs batch-10, no CP  out:", d(o1, oA2), "| state:", d(s1[0], sA2))
for cp in ("auto", True):
    try:
        o3, s3, _ = run([A], cp)
        print(f"alone CP={cp} vs no CP  out:", d(o1, o3), "| state:", d(s1, s3))
    except Exception as e:
        print(f"CP={cp} error:", type(e).__name__, str(e)[:200])
