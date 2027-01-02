import asyncio,sys,time,os,statistics as st
def threads(pid):
    d={}
    for t in os.listdir(f'/proc/{pid}/task'):
        try: f=open(f'/proc/{pid}/task/{t}/stat').read().rsplit(')',1)[1].split(); d[t]=(int(f[11]),int(f[12]))
        except Exception: pass
    return d
def kids(pid):
    r=[]
    for p in os.listdir('/proc'):
        if p.isdigit():
            try:
                if int(open(f'/proc/{p}/stat').read().rsplit(')',1)[1].split()[1])==pid: r+= [int(p)]+kids(int(p))
            except Exception: pass
    return r
async def main():
    from vllm import SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.engine.arg_utils import AsyncEngineArgs
    e=AsyncLLM.from_engine_args(AsyncEngineArgs(model='Qwen/Qwen3-0.6B-FP8',max_model_len=2048,max_num_seqs=4,gpu_memory_utilization=0.3,kv_cache_memory_bytes=1<<30,enforce_eager=False,enable_prefix_caching=False))
    async def one(i,n):
        ts=[];t0=time.perf_counter()
        async for o in e.generate({'prompt_token_ids':[1000+(i*7+j)%5000 for j in range(1000)]},SamplingParams(temperature=0,max_tokens=n,ignore_eos=True),f'r{i}-{n}-{t0}'): ts.append(time.perf_counter()-t0)
        return ts
    for i in range(3): await one(i,64)
    k=kids(os.getpid()); b={p:threads(p) for p in k}; w=time.perf_counter(); T=[]; I=[]; F=[]
    for i in range(12):
        ts=await one(10+i,256); T.append(ts[0]*1e3); F.append([x*1e3 for x in ts[:4]]); I+=[(y-x)*1e3 for x,y in zip(ts,ts[1:])]
    w=time.perf_counter()-w; hz=os.sysconf('SC_CLK_TCK'); best=('',0); tot=0
    for p in k:
        a=threads(p)
        for t,(u,s) in a.items():
            u0,s0=b[p].get(t,(0,0)); c=(u-u0+s-s0)/hz/w*100; tot+=c
            if c>best[1]: best=(open(f'/proc/{p}/comm').read().strip(),c)
    I.sort(); print(f"RES {sys.argv[1]} TTFT {st.median(T):.2f} first4 {[round(st.median(x),1) for x in zip(*F)]} ITL med {st.median(I):.3f} mean {st.mean(I):.3f} p99 {I[int(len(I)*.99)]:.3f} ms | child CPU {tot:.0f}% top thread {best[1]:.0f}% ({best[0]}) chunks {len(I)}",flush=True)
    e.shutdown()
if __name__=='__main__': asyncio.run(main())
