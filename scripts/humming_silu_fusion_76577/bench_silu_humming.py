# #76577 on GB10: SiluAndMul -> Humming down_proj, unfused vs fused input quant.
# Run as a pytest file so vLLM's default_vllm_config / dist_init fixtures apply:
#   cp bench_silu_humming.py <pr tree>/tests/compile/passes/
#   pytest -s -q tests/compile/passes/bench_silu_humming.py
# unfused: SiluAndMul (bf16 out) -> linear (Humming quantizes its own input)
# fused:   maybe_fused_act_quant (SiLU-mul inside Humming process_input) -> linear
# CUDA graph, 200 replays x 5, median.
import statistics

import pytest
import torch

import vllm.envs as envs
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMxFp8Config,
    ModelOptNvFp4Config,
)

SHAPES = [(12288, 4096), (17408, 5120)]  # (intermediate, hidden): Qwen3-8B, 27B
MS = [1, 4, 16, 64, 256, 1024, 4096]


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


def _linear(fmt, k, n):
    if fmt == "mxfp8":
        qc = ModelOptMxFp8Config.from_config({"quant_method": "mxfp8"})
    else:
        qc = ModelOptNvFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            kv_cache_quant_algo=None,
            exclude_modules=[],
        )
    with torch.device("cuda"):
        lin = ReplicatedLinear(k, n, bias=False, quant_config=qc,
                               params_dtype=torch.bfloat16)
        for name, p in lin.named_parameters():
            if p.dtype == torch.uint8:
                lo, hi = (120, 128) if "scale" in name else (0, 256)
                p.data.copy_(torch.randint(lo, hi, p.shape))
            else:
                p.data.copy_(torch.rand(p.shape) + 0.5)
        if fmt == "nvfp4":
            lin.input_scale.data.fill_(1 / 740.0)
        lin.quant_method.process_weights_after_loading(lin)
    return lin


@pytest.mark.parametrize("fmt", ["mxfp8", "nvfp4"])
def test_bench(default_vllm_config, dist_init, monkeypatch, fmt):
    monkeypatch.setattr(default_vllm_config.kernel_config, "linear_backend", "humming")
    monkeypatch.setattr(envs, "VLLM_STRICT_QUANT_SCHEME", True)
    torch.manual_seed(0)
    act = SiluAndMul()
    print(f"\n{torch.cuda.get_device_name()} {fmt}")
    print("fmt,K,N,M,unfused_us,fused_us,speedup")
    tu = tf = 0.0
    for k, n in SHAPES:
        lin = _linear(fmt, k, n)
        for m in MS:
            x = torch.randn(m, 2 * k, device="cuda", dtype=torch.bfloat16)
            assert isinstance(maybe_fused_act_quant(act, x, lin), QuantizedActivation)

            def unfused():
                return lin(act(x))

            def fused():
                return lin(maybe_fused_act_quant(act, x, lin))

            a, b = _time(unfused), _time(fused)
            tu += a
            tf += b
            print(f"{fmt},{k},{n},{m},{a:.2f},{b:.2f},{a / b:.3f}", flush=True)
    print(f"sum,{fmt},,,{tu:.1f},{tf:.1f},{tu / tf:.3f}")
