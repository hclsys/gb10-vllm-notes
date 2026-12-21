"""#76110 on GB10: Gemma RMSNorm -> Humming linear, unfused vs QuantizedActivation fusion.

unfused: flashinfer gemma_rmsnorm (bf16 out) -> Humming linear (quantizes the input itself)
fused:   gemma_add_rms_norm_quant (quantized out, row-major SF) -> Humming linear(QuantizedActivation)
CUDA graph, 200 replays x 5, median. No residual in either arm.
"""
import statistics

import torch
from flashinfer.norm import gemma_rmsnorm

import vllm.utils.humming as hm
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.humming import (
    prepare_humming_linear,
    quant_key_to_input_schema,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp8DynamicRowMajorSF,
    kNvfp4DynamicRowMajorSF,
)
from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import gemma_add_rms_norm_quant

CFG = {
    "nvfp4": (
        kNvfp4DynamicRowMajorSF,
        {
            "quant_method": "humming",
            "dtype": "float4e2m1",
            "group_size": 16,
            "scale_dtype": "float8e4m3",
            "weight_scale_type": "group",
            "weight_scale_2_type": "tensor",
        },
    ),
    "mxfp8": (
        kMxfp8DynamicRowMajorSF,
        {
            "quant_method": "humming",
            "dtype": "float8e4m3",
            "scale_dtype": "float8e8m0",
            "group_size": 32,
            "weight_scale_type": "group",
        },
    ),
}
K = 5120
NS = [10240, 34816]  # Qwen3.x-27B-ish qkv-ish / gate_up
MS = [1, 4, 16, 64, 256, 1024]


def make_layer(n, key, w_cfg):
    g = torch.Generator(device="cuda").manual_seed(0)
    layer = torch.nn.Module()
    layer.input_size_per_partition = K
    layer.output_partition_sizes = [n]
    layer.params_dtype = torch.bfloat16
    layer.has_bias = False
    schema = hm.BaseWeightSchema.from_config(w_cfg)
    w = torch.randn((n, K), generator=g, device="cuda", dtype=torch.bfloat16) * 0.1
    for name, val in schema.quant_tensor(w, schema, torch.bfloat16).items():
        if val is not None and val.numel() > 0:
            layer.register_parameter(name, torch.nn.Parameter(val, requires_grad=False))
    if key == kNvfp4DynamicRowMajorSF:
        layer.register_parameter(
            "input_scale_2",
            torch.nn.Parameter(
                torch.tensor([1 / 740.0], device="cuda"), requires_grad=False
            ),
        )
    fwd = prepare_humming_linear(
        layer,
        w_cfg,
        input_schema=quant_key_to_input_schema(key),
        allow_input_schema_fallback=False,
    )
    assert get_input_quant_key(layer) == key
    return layer, fwd


def time_graph(fn):
    fn()
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn()
    torch.cuda.synchronize()
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr):
        fn()
    for _ in range(20):
        gr.replay()
    out = []
    for _ in range(5):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record()
        for _ in range(200):
            gr.replay()
        b.record()
        torch.cuda.synchronize()
        out.append(a.elapsed_time(b) * 1e3 / 200)
    return statistics.median(out)


def main():
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    print("fmt,N,M,unfused_us,fused_us,speedup,rel_err")
    tot_u = tot_f = 0.0
    for fmt, (key, w_cfg) in CFG.items():
        for n in NS:
            layer, fwd = make_layer(n, key, w_cfg)
            scale = (
                layer.input_global_scale_inv
                if key == kNvfp4DynamicRowMajorSF
                else None
            )
            for m in MS:
                g = torch.Generator(device="cuda").manual_seed(m)
                x = torch.randn(m, K, generator=g, device="cuda").bfloat16()
                nw = (torch.randn(K, generator=g, device="cuda") * 0.1).bfloat16()

                def unfused():
                    y = gemma_rmsnorm(x, nw, 1e-6)
                    return fwd(y, skip_bias_add=True)

                def fused():
                    q, sf, _ = gemma_add_rms_norm_quant(x, None, nw, 1e-6, scale, key)
                    qa = QuantizedActivation(
                        data=q, scale=sf, orig_dtype=x.dtype,
                        orig_shape=x.shape, quant_key=key,
                    )
                    return fwd(qa, skip_bias_add=True)

                ou, of = unfused(), fused()
                ou = ou[0] if isinstance(ou, tuple) else ou
                of = of[0] if isinstance(of, tuple) else of
                rel = ((of.float() - ou.float()).norm() / ou.float().norm()).item()
                tu, tf = time_graph(unfused), time_graph(fused)
                tot_u += tu
                tot_f += tf
                print(f"{fmt},{n},{m},{tu:.2f},{tf:.2f},{tu / tf:.3f},{rel:.4f}",
                      flush=True)
    print(f"sum,,,{tot_u:.1f},{tot_f:.1f},{tot_u / tot_f:.3f}")


if __name__ == "__main__":
    main()
