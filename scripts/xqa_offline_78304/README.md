# XQA decode without prebuilt kernels or network on GB10 (vllm#78304)

GB10 (sm_121), FlashInfer 0.7.7, vLLM main ed14e31993 and PR 6c412625cd merged into it. Start with an empty FlashInfer cache dir.

- `offline_fi.py`: hides flashinfer-cubin and the JIT cache package, blocks HTTP, logs every try. Also works as a pytest plugin.
- `xqa_offline.py <heads> <kv heads>`: one decode call against a plain torch reference.
- `gate.py`: what `supports_trtllm_attention` answers offline.
