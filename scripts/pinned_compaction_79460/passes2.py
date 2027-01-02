# GPU loop while the kernel does its own proactive compaction. No root, nothing triggered by us.
# usage: HOST_BUF=none|pin|reg python passes2.py SECONDS
# files.txt: one path per line, big files (30+ GB total) to read so the page cache fills free memory
import subprocess, sys, threading, time, statistics as st, torch
from frag import score
KP = subprocess.check_output(["pgrep", "-x", "kcompactd0"], text=True).strip()
run = lambda: int(open(f"/proc/{KP}/schedstat").read().split()[0])  # ns on cpu
def vm():
    d = dict(l.split() for l in open("/proc/vmstat")); return int(d["pgmigrate_fail"]), int(d["pgmigrate_success"])
temp = lambda: int(subprocess.check_output(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"]))
busy, scores, stop = [], [], threading.Event()
def watch():
    p, v, t0, n = run(), vm(), time.monotonic(), 0
    while not stop.is_set():
        time.sleep(0.01); c, t = run(), time.monotonic()
        if c - p > 1_000_000:
            w = vm(); busy.append((t0, t, (c - p) / 1e6, w[0] - v[0], w[1] - v[1])); v = w
        p, t0, n = c, t, n + 1
        if n % 500 == 0:
            scores.append(score()[0]); v = vm()
            if temp() >= 85: stop.set()
a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
x = torch.ones(1 << 26, device="cuda")  # 256 MiB
import mmap, os
HOST, GB = os.environ.get("HOST_BUF", "none"), 16
if HOST == "pin": hb = torch.empty(GB << 30, dtype=torch.uint8, pin_memory=True); hb[::4096] = 1
if HOST == "reg":
    mm = mmap.mmap(-1, GB << 30); hb = torch.frombuffer(mm, dtype=torch.uint8); hb[::4096] = 1
    assert int(torch.cuda.cudart().cudaHostRegister(hb.data_ptr(), GB << 30, 0)) == 0 and hb.is_pinned()
print("host buffer", HOST)
def memfree(): return int(next(l for l in open("/proc/meminfo") if l.startswith("MemFree")).split()[1]) >> 10
# fill free memory with page cache (plain reads), then leave every second 4 KiB page of a 5 GiB mapping
def prep():
    buf = bytearray(16 << 20)
    for f in open("files.txt").read().split():
        with open(f, "rb", buffering=0) as h:
            while h.readinto(buf):
                if memfree() < 3000: break
        if memfree() < 3000: break
    import numpy as np
    m = mmap.mmap(-1, 5 << 30, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS); m.madvise(mmap.MADV_NOHUGEPAGE)
    np.frombuffer(m, dtype=np.uint8)[::4096] = 1
    for o in range(0, 5 << 30, 8192): m.madvise(mmap.MADV_DONTNEED, o, 4096)
    return m
t0 = time.monotonic(); keep = prep(); print("prep %.0fs" % (time.monotonic() - t0), "MemFree MiB", memfree(), score())
def step():
    t = time.monotonic(); a @ a; torch.cuda.synchronize(); m = time.monotonic()
    x.sum(); torch.cuda.synchronize(); return t, m, time.monotonic()
for _ in range(50): step()
print("score before", score()); th = threading.Thread(target=watch); th.start()
rows, end = [], time.monotonic() + float(sys.argv[1])
while time.monotonic() < end and not stop.is_set(): rows.append(step())
stop.set(); th.join()
ps = []
for b in busy:
    if ps and b[0] - ps[-1][1] < 0.5: ps[-1] = [ps[-1][0], b[1], ps[-1][2] + b[2], ps[-1][3] + b[3], ps[-1][4] + b[4]]
    else: ps.append(list(b))
inp = lambda r: any(r[0] < p[1] and r[2] > p[0] for p in ps)
q = lambda v, f: sorted(v)[int(f * (len(v) - 1))]
T0 = rows[0][0]; print("score during", sorted(set(scores)), "temp", temp(), "passes", len(ps))
for p in ps:
    r = [x for x in rows if x[0] < p[1] and x[2] > p[0]]
    print("pass t=%.1f wall=%.0fms cpu=%.0fms fail=%d ok=%d | n=%d" % (p[0] - T0, (p[1] - p[0]) * 1e3, p[2], p[3], p[4], len(r)),
          "matmul %.2f sum %.2f" % (st.median((y[1] - y[0]) * 1e3 for y in r), st.median((y[2] - y[1]) * 1e3 for y in r)) if r else "")
for name, sel in (("outside", [r for r in rows if not inp(r)]), ("during", [r for r in rows if inp(r)])):
    if sel:
        m = [(r[1] - r[0]) * 1e3 for r in sel]; s = [(r[2] - r[1]) * 1e3 for r in sel]
        print(name, "n=%d matmul med %.2f p99 %.2f max %.2f | sum med %.2f p99 %.2f max %.2f" % (len(sel), q(m, .5), q(m, .99), max(m), q(s, .5), q(s, .99), max(s)))
