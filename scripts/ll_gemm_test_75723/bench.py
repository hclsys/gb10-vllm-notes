# max(|out - fp64 ref| - rounding) of sm12x_bf16_ll_gemm, inputs built as the test builds them
import torch
from vllm.models.inkling2.nvidia.ops.ll_gemm_sm120 import sm12x_bf16_ll_gemm
for (n, k) in [(131, 130), (6552, 2304)]:
    worst = 0.0
    for seed in range(64):
        for dtype in (torch.bfloat16, torch.float32):
            for tokens in (1, 4, 8, 16):
                torch.manual_seed(seed)
                x = torch.randn(tokens, k + 8, device="cuda").bfloat16()[:, :k]
                w = torch.randn(n, k + 8, device="cuda").bfloat16()[:, :k]
                b = torch.randn(n, device="cuda").bfloat16()
                out = torch.empty(tokens, n, device="cuda", dtype=dtype)
                sm12x_bf16_ll_gemm(x, w, b, out=out)
                ref = x.double() @ w.double().T + b.double()
                rnd = (ref.to(dtype).double() - ref).abs()
                worst = max(worst, ((out.double() - ref).abs() - rnd).max().item())
    print(f"{n}x{k} worst {worst:.3g}")
# torch.mm row counts that match the kernel bit for bit (1 token repeated), 6552x2304
torch.manual_seed(0)
n, k = 6552, 2304
x = torch.randn(1, k, device="cuda").bfloat16(); w = torch.randn(n, k, device="cuda").bfloat16()
kern = torch.empty(1, n, device="cuda", dtype=torch.bfloat16); sm12x_bf16_ll_gemm(x, w, None, out=kern)
match = [r for r in range(1, 129) if torch.equal(torch.mm(x.expand(r, k).contiguous(), w.T)[:1], kern)]
print("mm rows matching kernel:", match[:5], "...", match[-5:], len(match))
