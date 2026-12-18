# Same as bench_cold.py, but each arm is captured in a torch.cuda.CUDAGraph:
# one graph = C GEMMs over C rotated weight copies (cold L2); time replay / C.
import torch, statistics
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize, swizzle_mxfp8_scale)
from vllm.utils import flashinfer as vfi
import b12x.gemm.mxfp8_linear as bx

torch.manual_seed(0)
dev = "cuda"
SHAPES = [(4096, 3072), (3072, 4096), (4608, 3072), (4096, 4096), (12288, 3072),
          (3072, 12288), (14336, 4096), (4096, 14336)]
MS = [1, 8, 16, 32, 64, 128, 512]

def graph_time(fns):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            for f in fns: f()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for f in fns: f()
    for _ in range(5): g.replay()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    out = []
    for _ in range(7):
        st.record()
        for _ in range(10): g.replay()
        en.record(); torch.cuda.synchronize()
        out.append(st.elapsed_time(en) * 1000 / (10 * len(fns)))
    return statistics.median(out)

print("N K M cutlass_graph_us b12x_graph_us bf16_graph_us")
for N, K in SHAPES:
    wbf = torch.randn(N, K, device=dev, dtype=torch.bfloat16) * 0.05
    wq, ws = mxfp8_e4m3_quantize(wbf, is_sf_swizzled_layout=False)
    ws2 = ws.view(N, K // 32).contiguous()
    ws_sw = swizzle_mxfp8_scale(ws2, M=N, K=K).contiguous()
    C = max(4, -(-96 * 2**20 // (N * K)))
    wqs = [wq.clone() for _ in range(C)]; wss = [ws_sw.clone() for _ in range(C)]
    # pack_weight aliases its input storage, so pack each rotated clone, not wq
    pws = [bx.pack_weight(wqs[i], ws2.clone()) for i in range(C)]
    Cb = max(2, C // 2)
    wbfs = [wbf.clone() for _ in range(Cb)]
    for M in MS:
        x = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
        def mk_cut(i):
            def f():
                xq, xs = mxfp8_e4m3_quantize(x, is_sf_swizzled_layout=True)
                return vfi.mm_mxfp8(xq, wqs[i].t(), xs, wss[i], out_dtype=torch.bfloat16, backend="cutlass")
            return f
        def mk_b12(i):
            return lambda: bx.mm(x, pws[i], expected_m=M)
        def mk_bf(i):
            return lambda: x @ wbfs[i].t()
        tc = graph_time([mk_cut(i) for i in range(C)])
        tb = graph_time([mk_b12(i) for i in range(C)])
        tf = graph_time([mk_bf(i) for i in range(Cb)])
        print(N, K, M, f"{tc:.1f}", f"{tb:.1f}", f"{tf:.1f}", flush=True)
