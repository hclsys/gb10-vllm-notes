# #77813 on GB10: DSv4.1 o_proj (inverse RoPE + grouped wo_a), b12x MXFP8 BMM vs emulation (BF16 bmm).
# CUDA graph, 200 replays x 5, median. Each graph runs several copies of the layer
# (>= 96 MiB of weights, own inputs each) so weights come from DRAM, not the 24 MiB L2.
import statistics, sys, types
import torch
from vllm.model_executor.kernels.linear import B12xMxfp8BmmLinearKernel, EmulationMxfp8LinearKernel, init_mxfp8_linear_kernel
from vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel import Mxfp8LinearLayerConfig
from vllm.models.deepseek_v4.nvidia.ops.o_proj import deep_gemm_fp8_o_proj

HPG, HD, RD, R = 8, 512, 64, 1024
K = HPG * HD
MS = [1, 2, 4, 8, 16, 32, 64, 128, 512, 2048]

def layer(cls, G, seed):
    g = torch.Generator("cuda").manual_seed(seed)
    w = (torch.randn((G * R, K), device="cuda", generator=g) * 0.05).to(torch.float8_e4m3fn)
    s = torch.randint(122, 129, (G * R, K // 32), dtype=torch.uint8, device="cuda", generator=g)
    k = cls(Mxfp8LinearLayerConfig(weight_shape=(G * R, K), bmm_batch_size=G))
    m = torch.nn.Module(); m.bmm_batch_size = G
    m.weight = torch.nn.Parameter(w, requires_grad=False)
    m.weight_scale = torch.nn.Parameter(s, requires_grad=False)
    m.quant_method = types.SimpleNamespace(apply=lambda l, x, bias=None: k.apply_weights(l, x, bias))
    k.process_weights_after_loading(m)
    return m

def timed(fn):
    fn(); torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(20): g.replay()
    out = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(200): g.replay()
        b.record(); torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / 200)
    return statistics.median(out)

@torch.inference_mode()
def main():
    order = sys.argv[1].split(",")
    print(torch.cuda.get_device_name(), torch.__version__, sys.version.split()[0], "order", order)
    print("auto:", type(init_mxfp8_linear_kernel(weight_shape=(2 * R, K), bmm_batch_size=2)).__name__)
    cos = torch.randn((4096, RD), device="cuda")
    C = {"emu": EmulationMxfp8LinearKernel, "b12x": B12xMxfp8BmmLinearKernel}
    print("G,T,emu_us,b12x_us,speedup,cos")
    for G in (2, 4, 8):
        n = max(2, -(-96 // (G * 4)))
        kw = dict(n_groups=G, heads_per_group=HPG, nope_dim=HD - RD, rope_dim=RD, o_lora_rank=R,
                  einsum_recipe=(1, 1, 32), tma_aligned_scales=True)
        res, outs = {a: {} for a in order}, {a: {} for a in order}
        for a in order:
            ls = [layer(C[a], G, i) for i in range(n)]
            for T in MS:
                gen = torch.Generator("cuda").manual_seed(T)
                xs = [torch.randn((T, G * HPG, HD), device="cuda", dtype=torch.bfloat16, generator=gen) for _ in ls]
                pos = torch.arange(T, device="cuda")
                run = lambda: [deep_gemm_fp8_o_proj(x, pos, cos, l, lambda z: z, **kw) for l, x in zip(ls, xs)]
                outs[a][T] = run()[0].float().flatten().cpu()
                res[a][T] = timed(run) / n
            del ls, xs; torch.cuda.empty_cache()
        for T in MS:
            c = torch.nn.functional.cosine_similarity(outs["emu"][T], outs["b12x"][T], dim=0).item()
            e, b = res["emu"][T], res["b12x"][T]
            print(f"{G},{T},{e:.2f},{b:.2f},{e/b:.2f},{c:.5f}", flush=True)
main()
