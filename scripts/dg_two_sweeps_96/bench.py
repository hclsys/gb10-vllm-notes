# DeepGEMM#96 author's bench, GB10 shapes, run once per arm. FP8, 64 heads, dim 128, page 64, next_n=4.
import sys, statistics, torch
from pathlib import Path
arm = sys.argv[1]
import vllm.third_party.deep_gemm as dg
hdr = Path(dg.__file__).parent / 'include/deep_gemm/scheduler/sm120_paged_mqa_logits.cuh'
assert ('kTwoSweeps' in hdr.read_text()) == (arm == 'patch')
print('#', arm, torch.cuda.get_device_name(), dg.get_num_sms(), torch.__version__, torch.version.cuda, flush=True)
def bench(b, k, mixed):
    L, h, d, page = k * 1024, 64, 128, 64
    torch.manual_seed(103 + 4*b)
    pages = b * L // page
    table = torch.randperm(pages, device='cuda', dtype=torch.int32).view(b, -1)
    lens = torch.arange(L-3, L+1, device='cuda', dtype=torch.int32).repeat(b, 1)
    q = torch.randn(b, 4, h, d, device='cuda').to(torch.float8_e4m3fn)
    w = torch.randn(4*b, h, device='cuda')
    buf = torch.empty(pages, page*(d+4), device='cuda', dtype=torch.uint8)
    for chunk in buf.split(4096):
        x = torch.randn(len(chunk), page, d, device='cuda')
        s = x.abs().amax(-1).clamp_min(1e-4) / 448.
        chunk[:, :page*d] = (x/s[..., None]).to(q.dtype).view(torch.uint8).flatten(1)
        chunk[:, page*d:] = s.view(torch.uint8)
    kv = buf.view(pages, page, 1, d+4)
    if mixed:
        cut = torch.randint(0, 3*L//4, (b, 1), device='cuda', dtype=torch.int32)
        cut[0] = 0
        lens -= cut
    def run(q, lens, table):
        meta = dg.get_paged_mqa_logits_metadata(lens, page, dg.get_num_sms())
        return dg.fp8_fp4_paged_mqa_logits((q, None), kv, w, lens, table, meta, L)
    fl = (q.view(-1, 1, h, d), lens.view(-1, 1), table.repeat_interleave(4, 0))
    gold = run(*fl)
    def timed(args):
        for _ in range(3): run(*args)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=torch.cuda.current_stream()): y = run(*args)
        g.replay()
        st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t = []
        for _ in range(9):
            g.replay(); st.record()
            for _ in range(8): g.replay()
            en.record(); en.synchronize(); t.append(st.elapsed_time(en)*1000/8)
        return statistics.median(t), y
    t, y = timed((q, lens, table))
    keep = torch.arange(L, device='cuda')[None, :] < lens.view(-1, 1)
    ok = torch.equal(y.view(torch.int32)[keep], gold.view(torch.int32)[keep])
    tf, _ = timed(fl)
    print(arm, b, k, mixed, round(t, 1), round(tf, 1), 'bitwise' if ok else 'DIFF', flush=True)
with torch.cuda.stream(torch.cuda.Stream()):
    for c in [(1,32,0),(4,32,0),(8,4,0),(8,32,0),(16,4,0),(16,32,0),(20,32,0),(24,32,0),(36,32,0),(48,32,0),(64,32,0),(16,128,0),(24,128,0),(36,16,0),(36,32,1),(64,4,0),(64,32,1)]:
        bench(*c)
