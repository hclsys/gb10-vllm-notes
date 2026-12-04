import torch, torch.nn.functional as F, sys
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_up_gate_mix_small_m_supported
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m
torch.manual_seed(0)
print("cap", torch.cuda.get_device_capability(), torch.cuda.get_device_name())
def timeit(fn, iters=200):
    for _ in range(10): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        fn()
        with torch.cuda.graph(g):
            for _ in range(iters): fn()
    torch.cuda.synchronize()
    ts=[]
    for _ in range(5):
        e0=torch.cuda.Event(True); e1=torch.cuda.Event(True)
        e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1)*1000/iters)
    return sorted(ts)[2]
for name,H,R in [("Qwen4-35B-A3B",2048,256),("Qwen3.8-Flash-Next",2560,320)]:
    D=4*H
    w=torch.randn(D,R,dtype=torch.bfloat16,device="cuda")*0.05
    assert hc_up_gate_mix_small_m_supported(w,4)
    for M in [1,2,4,8,16,32]:
        lr=torch.randn(M,R,dtype=torch.bfloat16,device="cuda")
        xn=torch.randn(M,D,dtype=torch.bfloat16,device="cuda")
        ref=hc_gate_mix(xn,F.linear(lr,w),4); out=hc_up_gate_mix_small_m(lr,xn,w)
        d=(ref.float()-out.float()).abs().max().item()
        tu=timeit(lambda: hc_gate_mix(xn,F.linear(lr,w),4))
        tf=timeit(lambda: hc_up_gate_mix_small_m(lr,xn,w))
        print(f"{name} M={M:2d} unfused {tu:6.2f}us fused {tf:6.2f}us x{tu/tf:4.2f} maxdiff {d:.4f}", flush=True)
