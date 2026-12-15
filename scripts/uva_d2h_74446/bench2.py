import sys, time, statistics as st, torch
from vllm.v1.worker.gpu import async_utils as au
def old(x): return x.to("cpu", non_blocking=True, copy=True).numpy()
new = au.async_copy_to_np
dev = torch.device("cuda")
cs = torch.cuda.Stream(); bs = torch.cuda.Stream()
def lat(fn, x, bulk=None, n=200):
    out = []
    for _ in range(n):
        torch.cuda.synchronize()
        if bulk is not None:
            with torch.cuda.stream(bs): bulk[1].copy_(bulk[0], non_blocking=True); be = torch.cuda.Event(); be.record(bs); au.register_inflight_d2h(be.query)
        ev = torch.cuda.Event()
        t0 = time.perf_counter()
        with torch.cuda.stream(cs):
            a = fn(x); ev.record(cs)
        ev.synchronize()
        out.append((time.perf_counter() - t0) * 1e6)
        del a
    return st.median(out)
def host(fn, x, n=2000):
    with torch.cuda.stream(cs):
        for _ in range(50): fn(x)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(n): a = fn(x)
        t1 = time.perf_counter(); torch.cuda.synchronize()
    return (t1 - t0) / n * 1e6
MB = int(sys.argv[1]) if len(sys.argv) > 1 else 256
g = torch.empty(MB << 20, dtype=torch.uint8, device=dev); h = torch.empty(MB << 20, dtype=torch.uint8, pin_memory=True)
torch.cuda.synchronize(); t0 = time.perf_counter(); h.copy_(g); torch.cuda.synchronize()
print(f"bulk {MB} MiB D2H alone: {(time.perf_counter()-t0)*1e3:.2f} ms")
for nb, dt in [(8, torch.int64), (256, torch.int32), (4096, torch.int32)]:
    x = torch.arange(nb // torch.empty(0, dtype=dt).element_size(), dtype=dt, device=dev)
    assert (new(x) == x.cpu().numpy()).all()
    r = {}
    for tag, fn in [("A", old), ("B", new), ("B2", new), ("A2", old)]:
        r[tag] = (host(fn, x), lat(fn, x), lat(fn, x, bulk=(g, h), n=30))
    print(f"{nb:5d} B | host/call us old {r['A'][0]:.1f}/{r['A2'][0]:.1f} new {r['B'][0]:.1f}/{r['B2'][0]:.1f}"
          f" | idle lat us old {r['A'][1]:.0f}/{r['A2'][1]:.0f} new {r['B'][1]:.0f}/{r['B2'][1]:.0f}"
          f" | behind bulk us old {r['A'][2]:.0f}/{r['A2'][2]:.0f} new {r['B'][2]:.0f}/{r['B2'][2]:.0f}")
