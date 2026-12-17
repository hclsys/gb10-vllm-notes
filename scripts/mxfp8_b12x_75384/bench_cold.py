# Per-GEMM MXFP8 linear on GB10: FlashInfer CUTLASS mm_mxfp8 (main default on SM12x)
# vs b12x mxfp8_linear (#75384 default) vs bf16 cuBLAS. Same paths as vLLM apply_weights.
import torch, statistics, sys
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize, swizzle_mxfp8_scale)
from vllm.utils import flashinfer as vfi
import b12x.gemm.mxfp8_linear as bx

torch.manual_seed(0)
dev = "cuda"
SHAPES = [(4096, 3072), (3072, 4096), (4608, 3072), (12288, 3072), (3072, 12288),
          (4096, 4096), (14336, 4096), (4096, 14336)]
MS = [1, 4, 8, 16, 32, 64]
REPS = 200

def t(fn):
    for _ in range(20): fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    out = []
    for _ in range(5):
        st.record()
        for _ in range(REPS): fn()
        en.record(); torch.cuda.synchronize()
        out.append(st.elapsed_time(en) * 1000 / REPS)
    return statistics.median(out)

print("N K M cutlass_us b12x_us bf16_us maxabs_b12x_vs_cutlass rel")
for N, K in SHAPES:
    wbf = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05
    wq, ws = mxfp8_e4m3_quantize(wbf, is_sf_swizzled_layout=False)
    ws2 = ws.view(N, K // 32)
    ws_sw = swizzle_mxfp8_scale(ws2.contiguous(), M=N, K=K).contiguous()
    # rotate enough weight copies to blow out the 24 MiB L2 (cold weights, like a real layer stack)
    C = max(2, -(-96 * 2**20 // (N * K)))
    wqs = [wq.clone() for _ in range(C)]; wss = [ws_sw.clone() for _ in range(C)]
    pws = [bx.pack_weight(wq.contiguous(), ws2.contiguous()) for _ in range(C)]
    wbfs = [wbf.clone() for _ in range(max(2, C // 2))]
    pw = pws[0]
    it = [0]
    for M in MS:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        def cut():
            i = it[0] = (it[0] + 1) % C
            xq, xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
            return vfi.mm_mxfp8(xq, wqs[i].t(), xs, wss[i], out_dtype=torch.bfloat16, backend="cutlass")
        def b12():
            i = it[0] = (it[0] + 1) % C
            return bx.mm(x, pws[i], expected_m=M)
        def bf():
            i = it[0] = (it[0] + 1) % len(wbfs)
            return x @ wbfs[i].t()
        a, b = cut(), b12()
        d = (a.float() - b.float()).abs().max().item()
        r = d / a.float().abs().max().item()
        print(N, K, M, f"{t(cut):.1f}", f"{t(b12):.1f}", f"{t(bf):.1f}", f"{d:.3g}", f"{r:.2g}", flush=True)
