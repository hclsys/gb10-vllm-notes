import torch, sys
from vllm.utils.b12x import get_b12x_intrinsics, get_b12x_blockscaled
intr, bs = get_b12x_intrinsics(), get_b12x_blockscaled()
n, k, m = 4096, 4096, 16
w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
x = torch.randint(0, 256, (m, k // 2), dtype=torch.uint8, device="cuda")
for name, vec in (("nvfp4", 16), ("mxfp4", 32)):
    ws = intr.swizzle_block_scale(torch.randint(40, 56, (n, k // vec), dtype=torch.uint8, device="cuda"))
    xs = intr.swizzle_block_scale(torch.randint(40, 56, (128, k // vec), dtype=torch.uint8, device="cuda"))
    try:
        if name == "nvfp4":
            y = bs.mm_nvfp4(x, xs, w, ws, torch.ones(1, device="cuda"), out_dtype=torch.bfloat16)
        else:
            y = bs.mm_mxfp4(x, xs, w, ws, out_dtype=torch.bfloat16)
        torch.cuda.synchronize(); print(name, "OK", tuple(y.shape))
    except Exception as e:
        c = e.__cause__ or e
        print(name, "FAIL", type(c).__name__, str(c)[-120:])
