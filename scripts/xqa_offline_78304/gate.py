import offline_fi, time
from vllm.utils.flashinfer import supports_trtllm_attention as s
t=time.time(); print("decode", s(is_prefill=False), "prefill", s(is_prefill=True), "http tries", len(offline_fi.calls), f"{time.time()-t:.2f}s")
