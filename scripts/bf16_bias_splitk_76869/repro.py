# pytorch#207005 / vllm#76869 on GB10: bf16 F.linear + large bias, reduced-precision reduction on/off.
import torch
import torch.nn.functional as F

torch.set_float32_matmul_precision("highest")
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), torch.cuda.get_device_capability(),
      "cublasLt", torch._C._cuda_getCompiledVersion() if hasattr(torch._C, "_cuda_getCompiledVersion") else "")
SHAPES = {"0.5B": (1152, 896), "1.5B": (2048, 1536), "3B": (2560, 2048), "7B": (4608, 3584)}
MS = [1, 8, 16, 32, 47, 64, 96, 122, 130, 160, 256, 1024]
bad = 0
tot = 0
for name, (N, K) in SHAPES.items():
    g = torch.Generator(device="cuda").manual_seed(0)
    W = (torch.randn(N, K, device="cuda", generator=g) / K**0.5).bfloat16()
    b = torch.full((N,), 316.0, device="cuda", dtype=torch.bfloat16)
    for M in MS:
        x = torch.randn(M, K, device="cuda", generator=g).bfloat16()
        sig = x.float() @ W.float().T
        row = []
        for reduced in (True, False):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
            y = F.linear(x, W, b).float()
            err = (y - sig - b.float()).abs().max().item()
            corr = torch.corrcoef(torch.stack([(y - b.float()).flatten(), sig.flatten()]))[0, 1].item()
            row.append((err, corr))
        tot += 1
        flag = "BAD" if row[0][0] > 1.5 else ""
        bad += bool(flag)
        print(f"{name} N={N} K={K} M={M}: reduced max_err={row[0][0]:.2f} corr={row[0][1]:.3f} | "
              f"off max_err={row[1][0]:.2f} corr={row[1][1]:.3f} {flag}")
print(f"bad {bad}/{tot}")
