# #76583 on GB10: WNA16 dense linear, Humming vs Marlin (the order this PR flips).
# Run as a pytest file inside the PR tree so vLLM's fixtures apply:
#   cp bench_wna16_linear.py <pr tree>/tests/quantization/
#   pytest -s -q tests/quantization/bench_wna16_linear.py
# Compressed-tensors W4A16 / W8A16 ReplicatedLinear, random packed weights,
# --linear-backend humming vs marlin. CUDA graph, 200 replays x 5, median.
# Each graph cycles through copies of the layer (>= 96 MiB) so weights come
# from DRAM; times are per layer.
import statistics

import pytest
import torch

from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
    CompressedTensorsConfig,
)

SHAPES = [(4096, 6144), (4096, 24576), (12288, 4096), (5120, 34816), (17408, 5120)]
MS = [1, 2, 4, 8, 16, 32, 64, 256, 1024]
SCHEMES = {
    "int4_g128_sym": dict(num_bits=4, group_size=128, symmetric=True),
    "int4_g128_asym": dict(num_bits=4, group_size=128, symmetric=False),
    "int4_g32_sym": dict(num_bits=4, group_size=32, symmetric=True),
    "int8_g128_sym": dict(num_bits=8, group_size=128, symmetric=True),
}


def _ct_config(num_bits, group_size, symmetric):
    return CompressedTensorsConfig.from_config({
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "ignore": [],
        "config_groups": {
            "group_0": {
                "targets": ["Linear"],
                "weights": {
                    "num_bits": num_bits,
                    "type": "int",
                    "symmetric": symmetric,
                    "strategy": "group",
                    "group_size": group_size,
                    "dynamic": False,
                    "actorder": None,
                },
                "input_activations": None,
            }
        },
    })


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


def _layer(qc, k, n):
    with torch.device("cuda"):
        lin = ReplicatedLinear(k, n, bias=False, quant_config=qc,
                               params_dtype=torch.bfloat16, prefix="bench")
        g = torch.Generator(device="cuda").manual_seed(0)
        for name, p in lin.named_parameters():
            if p.dtype in (torch.int32, torch.int8, torch.uint8):
                p.data.copy_(torch.randint(0, 2**15, p.shape, generator=g,
                                           device="cuda").to(p.dtype))
            elif p.dtype.is_floating_point:
                p.data.copy_(torch.rand(p.shape, generator=g, device="cuda") * 0.01
                             + 0.001)
        lin.quant_method.process_weights_after_loading(lin)
    return lin


@pytest.mark.parametrize("scheme", list(SCHEMES))
def test_bench(default_vllm_config, dist_init, monkeypatch, scheme):
    torch.manual_seed(0)
    qc = _ct_config(**SCHEMES[scheme])
    print(f"\n{torch.cuda.get_device_name()} {scheme}")
    print("scheme,K,N,M,marlin_us,humming_us,humming_speedup,kernels")
    tm = th = 0.0
    for k, n in SHAPES:
        # Enough copies that one pass reads >= 96 MiB of weights, so each
        # layer comes from DRAM, not L2 (GB10 L2 is 24 MiB).
        wbytes = k * n * SCHEMES[scheme]["num_bits"] // 8
        copies = max(1, -(-96 * 2**20 // wbytes))
        lins = {}
        for be in ("marlin", "humming"):
            monkeypatch.setattr(default_vllm_config.kernel_config,
                                "linear_backend", be)
            lins[be] = [_layer(qc, k, n) for _ in range(copies)]
        names = "/".join(type(lins[b][0].scheme.kernel).__name__
                         if hasattr(lins[b][0], "scheme") else "?" for b in lins)
        names += f" x{copies}"

        def run(ls, x):
            for lin in ls:
                lin(x)

        for m in MS:
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            a = _time(lambda: run(lins["marlin"], x)) / copies
            b = _time(lambda: run(lins["humming"], x)) / copies
            tm += a
            th += b
            print(f"{scheme},{k},{n},{m},{a:.2f},{b:.2f},{a / b:.3f},{names}",
                  flush=True)
        del lins
        torch.cuda.empty_cache()
    print(f"sum,{scheme},,,{tm:.1f},{th:.1f},{tm / th:.3f}")
