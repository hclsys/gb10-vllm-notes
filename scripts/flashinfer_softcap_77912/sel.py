import torch
from vllm.v1.attention.selector import get_attn_backend
from tests.config_utils import create_test_vllm_config
from vllm.config import set_current_vllm_config
import inspect; print(inspect.signature(get_attn_backend))
c = create_test_vllm_config(model_config_kwargs={"dtype": torch.float16, "enforce_eager": True})
with set_current_vllm_config(c):
    print(get_attn_backend(head_size=256, dtype=torch.float16, num_heads=8, kv_cache_dtype=None))
