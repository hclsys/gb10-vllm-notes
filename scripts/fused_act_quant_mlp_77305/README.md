# vllm#77305 on GB10: maybe_fused_act_quant in Qwen3MLP / DeepseekV2MLP

PR files from `2565364e13` on main `63e71198aa`. GPU clock locked to 2000 MHz (thermal).

    cp bench_mlp_fused.py <tree>/tests/compile/passes/
    pytest -s -q tests/compile/passes/bench_mlp_fused.py

Columns: mlp, M, main path us, PR path us, speedup, fused (QuantizedActivation), down_proj kernel, rel err PR vs main.
