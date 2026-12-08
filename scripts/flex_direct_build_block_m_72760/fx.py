import sys, statistics, torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
hd, S = int(sys.argv[1]), int(sys.argv[2])
H, KVH = 16, 4
torch.manual_seed(0)
dev = "cuda"
q = torch.randn(1, H, S, hd, device=dev, dtype=torch.bfloat16)
k = torch.randn(1, KVH, S, hd, device=dev, dtype=torch.bfloat16)
v = torch.randn(1, KVH, S, hd, device=dev, dtype=torch.bfloat16)
bm = create_block_mask(lambda b, h, qi, ki: qi >= ki, 1, 1, S, S, device=dev, BLOCK_SIZE=(128, 64))
ref = None
res = {}
for name, opts in [("main(128,64)", {"FORCE_USE_FLEX_ATTENTION": True, "BLOCK_M": 128, "BLOCK_N": 64}),
                   ("pr(32,64)", {"FORCE_USE_FLEX_ATTENTION": True, "BLOCK_M": 32, "BLOCK_N": 64}),
                   ("alt(64,64)", {"FORCE_USE_FLEX_ATTENTION": True, "BLOCK_M": 64, "BLOCK_N": 64})]:
    torch._dynamo.reset()
    fn = torch.compile(lambda q, k, v, o=opts: flex_attention(q, k, v, block_mask=bm, enable_gqa=True, kernel_options=o), fullgraph=True)
    try:
        out = fn(q, k, v); torch.cuda.synchronize()
    except Exception as e:
        print(f"hd={hd} S={S} {name}: FAIL {type(e).__name__}: {[l for l in str(e).splitlines() if "Required" in l or "resource" in l][:1]}", flush=True); continue
    if ref is None: ref = out
    d = (out.float() - ref.float()).abs().max().item()
    ts = []
    for _ in range(7):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        s.record()
        for _ in range(10): fn(q, k, v)
        e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) / 10)
    res[name] = statistics.median(ts)
    print(f"hd={hd} S={S} {name}: {res[name]:.3f} ms  maxdiff={d:.3g}", flush=True)
