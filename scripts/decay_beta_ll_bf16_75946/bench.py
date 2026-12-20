"""#75946 on GB10: w_decay_beta decode GEMM, ll_bf16_gemm (PR path) vs cuBLAS (main path).
K=3072, N=24 (TP4 rank-local), 96 (TP1 full), M 1..32 (the PR's LL_BF16_DISPATCH_MAX_TOKENS).
Times: CUDA graph of 50 calls, median of 15 replays, per call."""
import statistics, torch
from vllm.models.mistral.mistral5.nvidia.gdp import _ll_bf16_linear, LL_BF16_DISPATCH_MAX_TOKENS
from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm_kernel

K = 3072
NS = [24, 96]
MS = [1, 2, 3, 4, 5, 8, 16, 32]
REP, REPLAYS = 50, 15

def graph_time(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(REP):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPLAYS):
        a, b = torch.cuda.Event(True), torch.cuda.Event(True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000 / REP)
    return statistics.median(ts)

print(f"GPU {torch.cuda.get_device_name()} cc {torch.cuda.get_device_capability()} max_tokens={LL_BF16_DISPATCH_MAX_TOKENS}")
tot_cb = tot_ll = 0.0
for N in NS:
    for M in MS:
        torch.manual_seed(0)
        x = torch.randn(M, K, dtype=torch.bfloat16, device="cuda")
        w = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.02
        ref = (x.double() @ w.double().T)
        ll_bf16_gemm_kernel.compile(ll_bf16_gemm_kernel.dispatch(M=M, K=K, N=N))
        out_ll = _ll_bf16_linear(x, w, LL_BF16_DISPATCH_MAX_TOKENS)
        out_cb = torch.mm(x, w.T)
        e_ll = (out_ll.double() - ref).abs().max().item()
        e_cb = (out_cb.double() - ref).abs().max().item()
        t_cb = graph_time(lambda: torch.mm(x, w.T))
        t_ll = graph_time(lambda: _ll_bf16_linear(x, w, LL_BF16_DISPATCH_MAX_TOKENS))
        tot_cb += t_cb; tot_ll += t_ll
        print(f"N={N:3d} M={M:2d} cublas {t_cb:6.2f} us  ll {t_ll:6.2f} us  x{t_cb/t_ll:4.2f}  maxerr cublas {e_cb:.2e} ll {e_ll:.2e}")
print(f"sum cublas {tot_cb:.2f} us  ll {tot_ll:.2f} us  x{tot_cb/tot_ll:.2f}")
