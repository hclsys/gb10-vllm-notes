import sys, torch, statistics
S, arm, rows, vis, cols, k = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:7])
torch.ops.load_library(f"{S}/{arm}/b2/hcltk_{arm}.so")
op = getattr(torch.ops, f"hcltk_{arm}").persistent_topk
g = torch.Generator(device="cuda").manual_seed(0)
logits = torch.randn(rows, cols, device="cuda", generator=g)
lengths = torch.full((rows,), vis, dtype=torch.int32, device="cuda")
ws = torch.empty(64 << 20, dtype=torch.uint8, device="cuda")
ref = torch.topk(logits[:, :vis], k, dim=1).indices.sort(dim=1).values
outs = [torch.empty(rows, k, dtype=torch.int32, device="cuda") for _ in range(10)]
s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for o in outs: op(logits, lengths, o, ws, k, cols)
torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
gr = torch.cuda.CUDAGraph()
with torch.cuda.graph(gr):
    for o in outs: op(logits, lengths, o, ws, k, cols)
t = []
for _ in range(7):
    for _ in range(3): gr.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True); e0.record()
    for _ in range(20): gr.replay()
    e1.record(); torch.cuda.synchronize(); t.append(e0.elapsed_time(e1) * 1000 / 20)
exact = all(torch.equal(o.sort(dim=1).values.long(), ref) for o in outs)
print(f"RES {statistics.median(t):.1f} {exact}")
