import time, torch
from vllm.v1.worker.gpu import async_utils as au
from vllm.platforms import current_platform
dev = torch.device("cuda"); x = torch.arange(64, dtype=torch.int32, device=dev)
au.async_copy_to_np(x)
pool = au._UVA_D2H_POOLS[(0, 4096)]
def t(fn, n=3000):
    for _ in range(50): fn()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter() - t0) / n * 1e6
def acq():
    s = pool.acquire(); pool.release(s)
print(f"is_uva_available()        {t(au.is_uva_available):.2f} us")
print(f"current_platform.is_cuda  {t(current_platform.is_cuda):.2f} us")
print(f"is_current_stream_capturing {t(torch.cuda.is_current_stream_capturing):.2f} us")
print(f"current_device_index      {t(torch.accelerator.current_device_index):.2f} us")
print(f"pool.acquire+release      {t(acq):.2f} us")
print(f"src reshape/view chain    {t(lambda: x.reshape(-1).view(torch.uint8).view(torch.int64)):.2f} us")
print(f"slot.uva_u8[:256].view    {t(lambda: pool._free[0].uva_u8[:256].view(torch.int64)):.2f} us")
print(f"pool slots allocated      {pool._allocated}")
