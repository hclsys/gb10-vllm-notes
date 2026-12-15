import time, torch, numpy as np
from vllm.v1.worker.gpu import async_utils as au
dev = torch.device("cuda"); cs = torch.cuda.Stream()
x = torch.arange(64, dtype=torch.int32, device=dev)
slot = au._UvaD2HSlot(4096); pool = au._UVA_D2H_POOLS.setdefault((0, 4096), au._UvaD2HPool(4096))
def t(fn, n=3000):
    with torch.cuda.stream(cs):
        for _ in range(50): fn()
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(n): fn()
        t1 = time.perf_counter(); torch.cuda.synchronize()
    return (t1 - t0) / n * 1e6
dst = slot.uva_u8[:256].view(torch.int64); src = x.view(torch.uint8).view(torch.int64)
ev = torch.Event(blocking=False)
print(f"bitwise_or kernel only   {t(lambda: torch.bitwise_or(src, 0, out=dst)):.1f} us")
print(f"+ event.record           {t(lambda: (torch.bitwise_or(src, 0, out=dst), ev.record())):.1f} us")
print(f"make_view (np lease)     {t(lambda: pool.make_view(slot, (64,), np.dtype(np.int32), 64)):.1f} us")
print(f"full async_copy_to_np    {t(lambda: au.async_copy_to_np(x)):.1f} us")
print(f"old .to(cpu).numpy()     {t(lambda: x.to('cpu', non_blocking=True, copy=True).numpy()):.1f} us")
