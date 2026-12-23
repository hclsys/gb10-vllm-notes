# #77305 on GB10: Qwen3MLP / DeepseekV2MLP forward, PR path (maybe_fused_act_quant)
# vs main path (SiluAndMul then down_proj), same module, same weights.
#   cp bench_mlp_fused.py <pr tree>/tests/compile/passes/
#   pytest -s -q tests/compile/passes/bench_mlp_fused.py
# Random packed weights. CUDA graph, 200 replays x 5, median. Each graph cycles
# 2 copies of the MLP so weights come from DRAM (>= 24 MiB L2); time per MLP.
import os
import statistics

import pytest
import torch

import vllm.envs as envs
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptMxFp8Config,
    ModelOptNvFp4Config,
)
from vllm.model_executor.models.deepseek_v2 import DeepseekV2MLP
from vllm.model_executor.models.qwen3 import Qwen3MLP

# (name, cls, hidden, intermediate)
MLPS = [
    ("qwen3_8b", Qwen3MLP, 4096, 12288),
    ("dsv2_lite_dense", DeepseekV2MLP, 2048, 10944),
    ("dsv2_lite_shared", DeepseekV2MLP, 2048, 2816),
]
MS = [int(m) for m in os.environ.get("BENCH_MS", "1,8,32,128,512,2048").split(",")]
COPIES = 2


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


def _qc(fmt):
    if fmt == "mxfp8":
        return ModelOptMxFp8Config.from_config({"quant_method": "mxfp8"})
    return ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
    )


def _mlp(cls, fmt, h, i):
    torch.set_default_dtype(torch.bfloat16)  # model dtype, as in a bf16 checkpoint
    with torch.device("cuda"):
        mlp = cls(h, i, "silu", quant_config=_qc(fmt), prefix="mlp")
        for name, p in mlp.named_parameters():
            if p.dtype == torch.uint8:
                lo, hi = (120, 128) if "scale" in name else (0, 256)
                p.data.copy_(torch.randint(lo, hi, p.shape))
            elif p.dtype.is_floating_point:
                p.data.copy_(torch.rand(p.shape) + 0.5)
        if fmt == "nvfp4":
            for lin in (mlp.gate_up_proj, mlp.down_proj):
                lin.input_scale.data.fill_(1 / 740.0)
        for lin in (mlp.gate_up_proj, mlp.down_proj):
            lin.quant_method.process_weights_after_loading(lin)
    torch.set_default_dtype(torch.float32)
    return mlp


def _kname(lin):
    qm = lin.quant_method
    for attr in ("kernel", "linear_kernel", "backend"):
        k = getattr(qm, attr, None)
        if k is not None:
            return k if isinstance(k, str) else type(k).__name__
    return type(qm).__name__


def _main_path(mlp, x):
    gate_up, _ = mlp.gate_up_proj(x)
    y = mlp.act_fn(gate_up)
    return mlp.down_proj(y)[0]


@pytest.mark.parametrize("backend", ["default", "humming"])
@pytest.mark.parametrize("fmt", ["mxfp8", "nvfp4"])
def test_bench(default_vllm_config, dist_init, monkeypatch, fmt, backend):
    if backend == "humming":
        monkeypatch.setattr(default_vllm_config.kernel_config, "linear_backend",
                            "humming")
        monkeypatch.setattr(envs, "VLLM_STRICT_QUANT_SCHEME", True)
    torch.manual_seed(0)
    print(f"\n{torch.cuda.get_device_name()} {fmt} {backend}")
    print("mlp,M,main_us,pr_us,speedup,fused,kernel")
    tm = tp = 0.0
    for name, cls, h, i in MLPS:
        mlps = [_mlp(cls, fmt, h, i) for _ in range(COPIES)]
        kname = _kname(mlps[0].down_proj)
        for m in MS:
            xs = [torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
                  for _ in range(COPIES)]
            gu, _ = mlps[0].gate_up_proj(xs[0])
            fused = isinstance(
                maybe_fused_act_quant(mlps[0].act_fn, gu, mlps[0].down_proj),
                QuantizedActivation)
            ref = _main_path(mlps[0], xs[0]).float()
            out = mlps[0](xs[0]).float()
            rel = ((out - ref).norm() / ref.norm().clamp_min(1e-6)).item()
            a = _time(lambda: [_main_path(p, x) for p, x in zip(mlps, xs)]) / COPIES
            b = _time(lambda: [p(x) for p, x in zip(mlps, xs)]) / COPIES
            tm += a
            tp += b
            print(f"{name},{m},{a:.2f},{b:.2f},{a / b:.3f},{fused},{kname},"
                  f"rel={rel:.2e}", flush=True)
        del mlps
        torch.cuda.empty_cache()
    print(f"sum,{fmt},{backend},{tm:.1f},{tp:.1f},{tm / tp:.3f}")
