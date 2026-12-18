import torch
from vllm.utils.flashinfer import flashinfer_mxfp4_quantize, flashinfer_scaled_fp4_mm
from vllm.model_executor.layers.fused_moe.experts.cutlass_moe import swizzle_mxfp4_scales
torch.manual_seed(0)
M, N, K = 16, 512, 1024
x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda")
xq, xs = flashinfer_mxfp4_quantize(x, backend="cute-dsl")
wq, ws = flashinfer_mxfp4_quantize(w, backend="cute-dsl")
print("shapes", xq.shape, xs.shape, wq.shape, ws.shape, ws.dtype)
try:
    out = flashinfer_scaled_fp4_mm(xq, wq, xs, ws, alpha=None, out_dtype=torch.bfloat16,
                                   backend="cute-dsl", block_size=32, use_nvfp4=False)
    torch.cuda.synchronize()
    ref = x.float() @ w.float().t()
    print("mm OK", tuple(out.shape), "rel err %.4f" % ((out.float()-ref).norm()/ref.norm()).item())
except Exception as e:
    import traceback; tb = traceback.format_exc().splitlines()
    print("mm FAIL", type(e).__name__, str(e)[:800]); print("\n".join(tb[-12:]))
