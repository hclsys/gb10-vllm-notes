# #77357 on GB10: Inkling-2-Mini MoE layer, NVFP4 and MXFP8 experts, PR vs base.
# Run inside each tree so vLLM's fixtures apply:
#   cp bench_mini_moe_fmt.py <tree>/tests/models/inkling2/
#   OUT=out.pt pytest -s -q tests/models/inkling2/bench_mini_moe_fmt.py
# Mini shapes: hidden 2304, intermediate 1152, 128 experts, top 8.
# Full layer (route + w13 + swiglu/quant + w2), random weights, seeded input.
# CUDA graph, 10-200 replays (~0.4 s) x 5, median. Each graph runs 4 copies of the layer
# (own weights and inputs), so nothing stays in the 24 MiB L2; times are per
# layer. OUT saves the first copy's output for a bitwise compare across trees.
import os
import statistics
from types import SimpleNamespace

import pytest
import torch

from tests.models.inkling2.test_moe import moe_module, random_mxfp8, random_nvfp4

E, TOPK, H, I = 128, 8, 2304, 1152
COPIES = 4
MS = [int(m) for m in os.environ.get(
    "BENCH_MS", "1,8,32,129,512,769,1024,2048,4096,4097,6144,8192").split(",")]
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


def _layer(fmt, seed):
    torch.manual_seed(seed)
    w = {
        "gate.weight": (torch.randn(E, H, device="cuda") * 0.05).bfloat16(),
        "gate.bias": torch.randn(E, device="cuda") * 0.01,
    }
    rand = random_nvfp4 if fmt == "nvfp4" else random_mxfp8
    for name, n, k in (("w13", 2 * I, H), ("w2", H, I)):
        p = f"experts.{name}_weight"
        w[p], w[f"{p}_scale"] = rand(E, n, k)
        w[f"{p}_amax"] = torch.rand(E, device="cuda") + 0.5
        w[f"{p}_outer_scale_denominator"] = torch.tensor([2688.0], device="cuda")
    with torch.device("cuda"):
        moe = moe_module.Inkling2MoE(CFG, fmt)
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
    a, b = torch.cuda.Event(True), torch.cuda.Event(True)
    a.record()
    for _ in range(5):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    n = max(10, min(200, int(400 / (a.elapsed_time(b) / 5))))
    out = []
    for _ in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(n):
            g.replay()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / n)
    return statistics.median(out)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_bench(dist_init, fmt):
    layers = [_layer(fmt, i) for i in range(COPIES)]
    print(f"\n{torch.cuda.get_device_name()} Inkling-2-Mini MoE {fmt}")
    print("fmt,M,tile,us_per_layer")
    outs = {}
    for m in MS:
        g = torch.Generator(device="cuda").manual_seed(m)
        xs = [torch.randn(m, H, device="cuda", generator=g).bfloat16()
              for _ in range(COPIES)]
        outs[m] = layers[0](xs[0]).cpu()

        def run():
            for moe, x in zip(layers, xs):
                moe(x)

        t = _time(run) / COPIES
        print(f"{fmt},{m},{layers[0].experts.plan(m).tile},{t:.2f}", flush=True)
        del xs
        torch.cuda.empty_cache()
    if "OUT" in os.environ:
        torch.save(outs, f"{os.environ['OUT']}_{fmt}.pt")
