import sys, torch
S, arm, rows, vis, cols, k, reps = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:8])
torch.ops.load_library(f"{S}/{arm}/b2/hcltk_{arm}.so")
op = getattr(torch.ops, f"hcltk_{arm}").persistent_topk
g = torch.Generator(device="cuda").manual_seed(0)
logits = torch.randn(rows, cols, device="cuda", generator=g)
lengths = torch.full((rows,), vis, dtype=torch.int32, device="cuda")
ws = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
vals = logits[:, :vis]; kth = torch.topk(vals, k, dim=1).values[:, -1:]
def check(out):
    o = out.long(); valid = (o >= 0) & (o < vis)
    got = torch.gather(vals, 1, o.clamp(0, vis - 1))
    srt = o.sort(1).values; dup = (srt[:, 1:] == srt[:, :-1]).any(1)
    bad = (~valid.all(1)) | (valid & (got < kth)).any(1) | dup
    return int(bad.sum()), int((~valid).sum()), int(dup.sum())
outs = [torch.empty(rows, k, dtype=torch.int32, device="cuda") for _ in range(10)]
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for o in outs: op(logits, lengths, o, ws, k, cols)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
print("warmup", [check(o) for o in outs][:3])
gr = torch.cuda.CUDAGraph()
with torch.cuda.graph(gr):
    for o in outs: op(logits, lengths, o, ws, k, cols)
tot = 0
for i in range(reps):
    for o in outs: o.fill_(-7)
    gr.replay(); torch.cuda.synchronize()
    c = [check(o) for o in outs]
    nb = sum(x[0] for x in c); tot += nb
    if nb: print("rep", i, "per-out (badrows, invalid, duprows):", c)
print(arm, rows, vis, "reps", reps, "total bad rows", tot)
