# odd token counts: b12x vs emulation, and does a row change with batch size
import sys, types; sys.argv = ["x", "emu,b12x"]
src = open(__file__.replace("edge.py", "bench.py")).read().rsplit("main()", 1)[0]; exec(src)
@torch.inference_mode()
def go():
    cos = torch.randn((4096, RD), device="cuda")
    for G in (2, 8):
        e, b = layer(EmulationMxfp8LinearKernel, G, 0), layer(B12xMxfp8BmmLinearKernel, G, 0)
        kw = dict(n_groups=G, heads_per_group=HPG, nope_dim=HD-RD, rope_dim=RD, o_lora_rank=R, einsum_recipe=(1,1,32), tma_aligned_scales=True)
        o = torch.randn((1100, G*HPG, HD), device="cuda", dtype=torch.bfloat16); p = torch.arange(1100, device="cuda")
        full = deep_gemm_fp8_o_proj(o, p, cos, b, lambda z: z, **kw)
        for T in (1, 3, 7, 17, 33, 63, 65, 127, 129, 255, 257, 511, 513, 1023, 1025):
            x = deep_gemm_fp8_o_proj(o[:T], p[:T], cos, b, lambda z: z, **kw)
            r = deep_gemm_fp8_o_proj(o[:T], p[:T], cos, e, lambda z: z, **kw)
            rel = ((x.double()-r.double()).norm(dim=1)/r.double().norm(dim=1)).max().item()
            print(G, T, "max row rel err %.4f" % rel, "bitwise same as in T=1100:", torch.equal(x, full[:T]), "finite", bool(x.isfinite().all()), flush=True)
go()
