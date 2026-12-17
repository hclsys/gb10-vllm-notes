import sys, torch, statistics
import vllm._custom_ops as ops
from vllm.triton_utils import triton
import vllm.v1.kv_offload.cpu.platforms.cuda as m
torch.manual_seed(0)
TOTAL = 512 << 20
def run(fn, reps=7):
    ts = []
    for i in range(reps + 2):
        s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize(); s.record(); fn(); e.record(); torch.cuda.synchronize()
        if i >= 2: ts.append(s.elapsed_time(e))
    return statistics.median(ts)
print("auto grid", m._resolve_num_sms(0))
for size in [1024, 4096, 16384, 28672, 32768, 65536, 262144, 1 << 20]:
    n = min(TOTAL // size, 1 << 20)
    src = torch.randint(0, 255, (n * size,), dtype=torch.uint8).pin_memory()
    dst = torch.empty(n * size, dtype=torch.uint8, device="cuda")
    perm = torch.randperm(n)
    sa = (src.data_ptr() + perm * size).to(torch.int64)
    da = (dst.data_ptr() + torch.arange(n) * size).to(torch.int64)
    sz = torch.full((n,), size, dtype=torch.int64)
    gib = n * size / 2**30
    chunk = min(triton.next_power_of_2(size), 8192)
    row = [f"{size//1024:>5} KiB n={n:>7}"]
    t = run(lambda: ops.swap_blocks_batch(sa, da, sz)); row.append(f"DMA {gib/(t/1e3):6.1f}")
    ok_dma = torch.equal(dst.view(n, size)[0], src.view(n, size)[perm[0]].cuda())
    for g in [12, m._resolve_num_sms(0), 48, 96, 192]:
        def f(g=g):
            m._swap_blocks_kernel[(min(g, n),)](sa.to("cuda", non_blocking=True), da.to("cuda", non_blocking=True), sz.to("cuda", non_blocking=True), n, BYTES_PER_CHUNK=chunk, num_warps=8)
        dst.zero_(); t = run(f)
        ok = torch.equal(dst.view(n, size)[-1], src.view(n, size)[perm[-1]].cuda())
        row.append(f"T{g} {gib/(t/1e3):6.1f}{'' if ok else '!'}")
    print(" | ".join(row) + ("" if ok_dma else " DMA-BAD"), flush=True)
    del src, dst
