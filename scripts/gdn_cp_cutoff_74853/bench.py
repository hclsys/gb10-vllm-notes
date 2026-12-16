# GB10: FlashInfer GDN prefill, regular vs chunk-parallel (use_cp), one sequence.
# args: qk heads, v heads (Qwen3.6-35B-A3B at TP1 = 16 32). Correctness: ref.py.
import sys, torch
from flashinfer.gdn_prefill import chunk_gated_delta_rule as f
torch.manual_seed(0)
dev = "cuda"
HQK, HV, D = int(sys.argv[1]), int(sys.argv[2]), 128
import flashinfer; print(flashinfer.__version__, torch.cuda.get_device_name(), torch.cuda.get_device_capability(), "SMs", torch.cuda.get_device_properties(0).multi_processor_count, "HQK", HQK, "HV", HV)
def run(T, cp, iters=20):
    q = torch.randn(T, HQK, D, device=dev, dtype=torch.bfloat16)
    k = torch.nn.functional.normalize(torch.randn(T, HQK, D, device=dev, dtype=torch.float32), dim=-1).bfloat16()
    v = torch.randn(T, HV, D, device=dev, dtype=torch.bfloat16)
    g = torch.rand(T, HV, device=dev).mul(0.1).add(0.9)
    b = torch.rand(T, HV, device=dev)
    st = torch.zeros(1, HV, D, D, device=dev)
    cu = torch.tensor([0, T], device=dev, dtype=torch.int32)
    call = lambda: f(q, k, v, g=g, beta=b, initial_state=st, output_final_state=True, cu_seqlens=cu, use_cp=cp, backend="flashinfer")
    o = call(); torch.cuda.synchronize()
    for _ in range(3): call()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ts = []
    for _ in range(iters):
        e0.record(); call(); e1.record(); torch.cuda.synchronize(); ts.append(e0.elapsed_time(e1)*1e3)
    ts.sort()
    return ts[len(ts)//2], o
for T in [1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384]:
    a, _ = run(T, False)
    c, _ = run(T, True)
    print(f"T={T:6d} regular {a:8.1f} us  cp {c:8.1f} us  cp/regular {c/a:5.2f}")
