# GB10 bench: kernel.apply with nvfp4_moe_w4a16 (small batch) vs b12x W4A4, same layer/weights.
import statistics, torch, pytest
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe import fused_topk
from tests.kernels.moe.test_b12x import _make_b12x_moe_case, _make_b12x_moe_kernel

@pytest.mark.parametrize("E,H,I", [(128, 2048, 768), (256, 2048, 512)])
@torch.inference_mode()
def test_bench(E, H, I, workspace_init):
    with set_current_vllm_config(VllmConfig(parallel_config=ParallelConfig(pipeline_parallel_size=1))):
        case = _make_b12x_moe_case("nvfp4", "nvfp4", tokens=16, num_experts=E, hidden_size=H, intermediate_size=I, topk=8)
        k = _make_b12x_moe_kernel(case.hidden_states, case.w1, case.w2, case.topk, case.activation, case.quant_config)
        tw, ti, _ = fused_topk(case.hidden_states, case.score, case.topk, renormalize=False)
        x = k.impl.fused_experts
        assert x._small_batch
        def run(n):
            return k.apply(hidden_states=case.hidden_states[:n], w1=case.w1, w2=case.w2, topk_weights=tw[:n], topk_ids=ti[:n],
                           activation=case.activation, global_num_experts=E, expert_map=None, apply_router_weight_on_input=False)
        flush = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")
        def t(n, reps=100):
            for _ in range(3): run(n)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                run(n)
            for _ in range(3): g.replay()
            ts = []
            for _ in range(reps):
                flush.zero_()
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record(); g.replay(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) * 1000)
            return statistics.median(ts)
        print(f"\nE={E} H={H} I={I}  us (CUDA graph replay, cold L2, median of 100)")
        for n in (1, 2, 4, 8, 16):
            x._small_batch = True; a1 = t(n)
            x._small_batch = False; b1 = t(n)
            x._small_batch = False; b2 = t(n)
            x._small_batch = True; a2 = t(n)
            print(f"M={n:>2}  w4a16 {a1:7.1f} / {a2:7.1f}   b12x {b1:7.1f} / {b2:7.1f}   x{(b1+b2)/(a1+a2):.2f}")
