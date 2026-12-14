# Triton vs DeepGEMM block-FP8 MoE at large M on GB10 (vllm#58989 follow-up).
import statistics, sys, torch
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.all2all_utils import maybe_make_prepare_finalize
from vllm.model_executor.layers.fused_moe.config import fp8_w8a8_moe_quant_config
from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import DeepGemmExperts
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts
from vllm.model_executor.layers.quantization.utils.fp8_utils import prepare_fp8_moe_layer_for_deepgemm
from vllm.v1.worker.workspace import init_workspace_manager
from tests.kernels.moe.utils import make_dummy_moe_config
sys.path.insert(0, ".")
from tdg import make_block_quant_fp8_weights

BS = [128, 128]
SHAPES = [(128, 2048, 768, 8), (64, 2048, 1408, 6)]  # E, K, I, topk
MS = [int(m) for m in sys.argv[1:]] or [1024, 4096, 8192]
init_workspace_manager(torch.device("cuda"))

def ms_time(fn, iters=20):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(iters):
        fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e) / iters

for E, K, I, topk in SHAPES:
    w1, w2, s1, s2 = make_block_quant_fp8_weights(E, I, K, BS)
    dw1, dw2, ds1, ds2 = prepare_fp8_moe_layer_for_deepgemm(w1.clone(), w2.clone(), s1.clone(), s2.clone(), tuple(BS))
    qt = fp8_w8a8_moe_quant_config(w1_scale=s1, w2_scale=s2, block_shape=BS)
    qd = fp8_w8a8_moe_quant_config(w1_scale=ds1, w2_scale=ds2, block_shape=BS)
    cfg = make_dummy_moe_config(num_experts=E, experts_per_token=topk, hidden_dim=K, intermediate_size=I)
    dg = mk.FusedMoEKernel(
        prepare_finalize=maybe_make_prepare_finalize(moe=cfg, quant_config=qd, allow_new_interface=True, use_monolithic=False),
        fused_experts=DeepGemmExperts(moe_config=cfg, quant_config=qd))
    for M in MS:
        deltas, tt, td, diffs = [], [], [], []
        for seed in range(6):
            torch.manual_seed(seed)
            x = (torch.randn(M, K, device="cuda", dtype=torch.bfloat16) / 10)
            logits = torch.randn(M, E, device="cuda")
            tw, ti = torch.topk(logits, topk, dim=-1)
            tw = torch.softmax(tw, -1)
            run_t = lambda: fused_experts(hidden_states=x, w1=w1, w2=w2, topk_weights=tw, topk_ids=ti, quant_config=qt)
            run_d = lambda: dg.apply(hidden_states=x, w1=dw1, w2=dw2, topk_weights=tw, topk_ids=ti,
                                     global_num_experts=E, activation=MoEActivation.SILU,
                                     apply_router_weight_on_input=False, expert_map=None)
            ot, od = run_t(), run_d(); torch.cuda.synchronize()
            diffs.append(((ot.float() - od.float()).norm() / ot.float().norm()).item())
            for _ in range(3): run_t(); run_d()
            a, b = [], []
            for r in range(4):  # interleaved A/B/B/A
                order = (run_t, run_d) if r % 2 == 0 else (run_d, run_t)
                for f in order:
                    (a if f is run_t else b).append(ms_time(f))
            ta, tb = statistics.median(a), statistics.median(b)
            tt.append(ta); td.append(tb); deltas.append((ta / tb - 1) * 100)
        print(f"E={E} K={K} I={I} top{topk} M={M}: triton {statistics.median(tt):.3f} ms, deepgemm {statistics.median(td):.3f} ms, "
              f"triton vs DG median {statistics.median(deltas):+.1f}% (seeds {min(deltas):+.1f}..{max(deltas):+.1f}), rel diff max {max(diffs):.4f}", flush=True)
