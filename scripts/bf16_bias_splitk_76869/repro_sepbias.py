# Same sweep, but bias added outside the GEMM: F.linear(x, W) + b, reduced precision ON.
import torch
import torch.nn.functional as F
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
SHAPES = {"0.5B": (1152, 896), "1.5B": (2048, 1536), "3B": (2560, 2048), "7B": (4608, 3584)}
MS = [1, 8, 16, 32, 47, 64, 96, 122, 130, 160, 256, 1024]
worst = (0, 1)
bad = 0
for name, (N, K) in SHAPES.items():
    g = torch.Generator(device="cuda").manual_seed(0)
    W = (torch.randn(N, K, device="cuda", generator=g) / K**0.5).bfloat16()
    b = torch.full((N,), 316.0, device="cuda", dtype=torch.bfloat16)
    for M in MS:
        x = torch.randn(M, K, device="cuda", generator=g).bfloat16()
        sig = x.float() @ W.float().T
        y = (F.linear(x, W) + b).float()
        err = (y - sig - b.float()).abs().max().item()
        corr = torch.corrcoef(torch.stack([(y - b.float()).flatten(), sig.flatten()]))[0, 1].item()
        bad += err > 1.5
        worst = (max(worst[0], err), min(worst[1], corr))
print(f"separate bias, reduced ON: bad {bad}/48, worst max_err={worst[0]:.2f} min corr={worst[1]:.3f}")
