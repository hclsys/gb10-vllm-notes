# vllm#75930 on GB10: QuACK FWHT vs the PyTorch path (fp32 copy + matmul) for block_hadamard_rotate.
# us per call from CUDA graph replay (200 replays). Numerics: max error in rounding steps vs fp64.
import torch
from vllm.model_executor.layers.quantization.input_hadamard import (
    block_hadamard_rotate, hadamard_matrix, quack_hadamard_transform)
from quack.transform.hadamard import hadamard_transform_fwd

dev = torch.device("cuda")
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.__version__)

def us(fn, reps=200):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3): fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    for _ in range(10): g.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    best = 1e9
    for _ in range(3):
        a.record()
        for _ in range(reps): g.replay()
        b.record(); torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) * 1e3 / reps)
    return best

# 1) size cap: which block sizes the probe accepts on sm_121
for size in (32, 256, 4096, 16384, 32768):
    try:
        x = torch.randn(4, size, device=dev, dtype=torch.bfloat16)
        y = hadamard_transform_fwd(x, scale=size**-0.5)
        ref = (x.double() @ hadamard_matrix(size, dev).double())
        ok = torch.allclose(y.double(), ref, rtol=2e-2, atol=2e-2)
        print(f"raw quack size {size}: ran, close={ok}")
    except Exception as e:
        print(f"raw quack size {size}: {type(e).__name__}: {str(e)[:120]}")
    print(f"  probe size {size}: {'kernel' if quack_hadamard_transform(size, torch.bfloat16, dev) else 'None (PyTorch path)'}")

# 2) timing + numerics
print("\nK, block, M, dtype | torch us | quack us | speedup | err steps torch / quack")
tot_t = tot_q = 0.0
for K in (4096, 14336):
    for size in (32, 256):
        H = hadamard_matrix(size, dev)
        fwht = quack_hadamard_transform(size, torch.bfloat16, dev)
        for M in (1, 32, 512, 4096):
            for dtype in (torch.bfloat16, torch.float16):
                torch.manual_seed(0)
                x = torch.randn(M, K, device=dev, dtype=dtype)
                t_t = us(lambda: block_hadamard_rotate(x, H))
                t_q = us(lambda: block_hadamard_rotate(x, H, fwht))
                tot_t += t_t; tot_q += t_q
                ref = (x.double().unflatten(-1, (-1, size)) @ H.double()).flatten(-2)
                step = (ref.abs().unflatten(-1, (-1, size)).amax(-1, keepdim=True)
                        .expand(-1, -1, size).flatten(-2))
                eps = torch.finfo(dtype).eps
                def err(y): return ((y.double() - ref).abs() / (step * eps)).max().item()
                e_t = err(block_hadamard_rotate(x, H)); e_q = err(block_hadamard_rotate(x, H, fwht))
                print(f"{K}, {size}, {M}, {str(dtype)[6:]} | {t_t:.1f} | {t_q:.1f} | {t_t/t_q:.2f}x | {e_t:.3f} / {e_q:.3f}")
print(f"sum: torch {tot_t:.1f} us, quack {tot_q:.1f} us, {tot_t/tot_q:.2f}x")
