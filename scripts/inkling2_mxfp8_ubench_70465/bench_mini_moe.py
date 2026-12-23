# #70465 on GB10: Inkling-2-Mini MoE layer (MXFP8 experts), PR vs merge base.
# Run inside each tree so vLLM's fixtures apply:
#   cp bench_mini_moe.py <tree>/tests/models/inkling2/
#   pytest -s -q tests/models/inkling2/bench_mini_moe.py
# Mini shapes: hidden 2304, intermediate 1152, 128 experts, top 8.
# Full layer (route + w13 + swiglu/quant + w2), random MXFP8 weights.
# CUDA graph, 200 replays x 5, median. Each graph runs 4 copies of the layer
# (4 x ~1 GiB of expert weights, own inputs each), so weights and activations
# come from DRAM, not the 24 MiB L2; times are per layer.
import os
import statistics
from types import SimpleNamespace

import torch

from tests.models.inkling2.test_moe import moe_module, random_mxfp8

E, TOPK, H, I = 128, 8, 2304, 1152
COPIES = 4
MS = [int(m) for m in os.environ.get("BENCH_MS", "1,4,16,64,256,1024,2048,3072,4096,8192,16384").split(",")]
CFG = SimpleNamespace(
    hidden_size=H,
    intermediate_size=I,
    n_routed_experts=E,
    n_shared_experts=0,
    num_experts_per_tok=TOPK,
    route_scale=8.0,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    use_gate_bias=True,
)


def _layer(seed):
    torch.manual_seed(seed)
    w = {
        "gate.weight": (torch.randn(E, H, device="cuda") * 0.05).bfloat16(),
        "gate.bias": torch.randn(E, device="cuda") * 0.01,
    }
    for name, n, k in (("w13", 2 * I, H), ("w2", H, I)):
        p = f"experts.{name}_weight"
        w[p], w[f"{p}_scale"] = random_mxfp8(E, n, k)
    with torch.device("cuda"):
        moe = moe_module.Inkling2MoE(CFG, "mxfp8")
    for name, param in moe.named_parameters():
        param.weight_loader(param, w[name])
    moe.experts.process_weights_after_loading()
    return moe


def _time(fn):
    fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(20):
        g.replay()
    out = []
    for _ in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(200):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / 200)
    return statistics.median(out)


def test_bench(dist_init):
    layers = [_layer(i) for i in range(COPIES)]
    print(f"\n{torch.cuda.get_device_name()} Inkling-2-Mini MoE mxfp8")
    print("M,us_per_layer")
    for m in MS:
        xs = [torch.randn(m, H, device="cuda").bfloat16() for _ in range(COPIES)]

        def run():
            for moe, x in zip(layers, xs):
                moe(x)

        t = _time(run) / COPIES
        print(f"{m},{t:.2f}", flush=True)
        del xs
        torch.cuda.empty_cache()
