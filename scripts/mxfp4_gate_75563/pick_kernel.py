import torch
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import init_mxfp4_linear_kernel
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic
with set_current_vllm_config(VllmConfig()):
    for key in (kMxfp4Dynamic, None):
        try:
            k = init_mxfp4_linear_kernel(key)
            print("act", "mxfp4-dyn" if key else "none(W4A16)", "->", type(k).__name__)
        except Exception as e:
            print("act", key, "-> FAIL", type(e).__name__, str(e)[:300])
