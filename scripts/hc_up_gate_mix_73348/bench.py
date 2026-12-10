import torch, torch.nn.functional as F
from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix, hc_up_gate_mix_triton
HC=4
def t(fn, it=200):
    for _ in range(20): fn()
    torch.cuda.synchronize()
    s=torch.cuda.Event(enable_timing=True); e=torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(it): fn()
    e.record(); torch.cuda.synchronize()
    return s.elapsed_time(e)/it*1000
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())
for hidden, rank in [(2560,320),(2048,256)]:
    for m in [33,64,128,512,2048,8192]:
        g=torch.Generator(device="cuda").manual_seed(0)
        kw=dict(dtype=torch.bfloat16, device="cuda", generator=g)
        lr=torch.randn(m, rank+16, **kw)[:, :rank]; xn=torch.randn(m, HC*hidden, **kw)
        w=torch.randn(HC*hidden, rank, **kw)*rank**-0.5
        a=hc_up_gate_mix_triton(lr,xn,w); b=hc_gate_mix(xn,F.linear(lr,w),HC)
        torch.testing.assert_close(a,b,atol=1e-2,rtol=1e-2)
        tu=[];tt=[]
        for _ in range(2):
            tu.append(t(lambda: hc_gate_mix(xn,F.linear(lr,w),HC))); tt.append(t(lambda: hc_up_gate_mix_triton(lr,xn,w)))
            tt.append(t(lambda: hc_up_gate_mix_triton(lr,xn,w))); tu.append(t(lambda: hc_gate_mix(xn,F.linear(lr,w),HC)))
        print(f"h={hidden} r={rank} M={m}: unfused {min(tu):.1f} us (A-A drift {abs(tu[0]-tu[-1])/min(tu)*100:.1f}%), triton {min(tt):.1f} us, ratio {min(tu)/min(tt):.2f}x")
