# humming-kernels 0.1.21.post1 vs 0.1.22 on GB10 (sm_121): dense HummingLayer,
# 128x128 block-scaled weights + token-wise FP8 inputs (humming#310).
# Each CUDA graph cycles >= 96 MiB of layer copies, so weights come from DRAM.
import importlib.metadata as md
import statistics

import torch
from humming.layer import HummingLayer

SHAPES = [(4096, 4096), (4096, 12288), (12288, 4096)]  # (K, N)
MS = [1, 16, 64, 256, 1024, 4096]


def cfg(dtype, scale, group):
    c = {"dtype": dtype, "scale_dtype": "float32", "weight_scale_type": scale}
    if scale != "channel":
        c["group_size"] = group
    if scale == "block":
        c["group_size_n"] = group
    return c


CASES = {
    "fp8_block128": cfg("float8e4m3", "block", 128),
    "uint4_block128": cfg("uint4", "block", 128),
}


def layer(k, n, wc, w):
    m = HummingLayer(shape_n=n, shape_k=k, weight_config=wc,
                     input_config={"dtype": "float8e4m3"},
                     torch_dtype=torch.bfloat16).to("cuda")
    m.load_from_unquantized(w)
    m.transform()
    return m


def timed(fn, copies):
    fn(); fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(10):
        g.replay()
    out = []
    for _ in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(50):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / 50 / copies)
    return statistics.median(out)


print(torch.cuda.get_device_name(), "humming", md.version("humming-kernels"), flush=True)
print("case,K,N,M,us,rel_err")
for name, wc in CASES.items():
    for k, n in SHAPES:
        torch.manual_seed(0)
        w = torch.randn(n, k, device="cuda")
        copies = max(1, -(-96 * 2**20 // (k * n * (4 if "uint4" in name else 8) // 8)))
        try:
            ls = [layer(k, n, wc, w) for _ in range(copies)]
            for m in MS:
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                ref = x.float() @ w.T
                err = ((ls[0](x).float() - ref).norm() / ref.norm()).item()

                def run():
                    for l in ls:
                        l(x)
                print(f"{name},{k},{n},{m},{timed(run, copies):.1f},{err:.4f}", flush=True)
        except Exception as e:
            print(f"{name},{k},{n},-,REFUSED,{type(e).__name__}: {str(e)[:150]}", flush=True)
        ls = None
        torch.cuda.empty_cache()
