import sys
from statistics import median
from time import perf_counter_ns, thread_time_ns
import torch
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu.async_utils import AsyncOutput, new_d2h_stream
from vllm.v1.worker.gpu.sample.output import SamplerOutput
device=torch.device("cuda:0"); main,copy=torch.Stream(device),new_d2h_stream(device)
def p99(v): return sorted(v)[int(len(v)*.99)-1]
with main:
    ids=torch.tensor([[5],[7]],device=device); n=torch.ones(2,device=device,dtype=torch.int32)
    s=SamplerOutput(ids,None,None,n,torch.zeros_like(n))
    for cyc,N in ((20_000,400),(1_000_000,400),(10_000_000,200),(20_000_000,150)):
        w,c=[],[]
        for i in range(N+20):
            torch.cuda._sleep(cyc)
            o=AsyncOutput(ModelRunnerOutput(req_ids=["a","b"]),s,n,main,copy,False,None)
            t,a=perf_counter_ns(),thread_time_ns(); r=o.get_output(); ca=thread_time_ns()-a; wa=perf_counter_ns()-t
            assert r.sampled_token_ids==[[5],[7]]
            if i>=20: w.append(wa/1e6); c.append(ca/1e6)
        print(f"RES {sys.argv[1]} ev={type(o.copy_event).__name__} cyc={cyc} wall med {median(w):.4f} p99 {p99(w):.4f} max {max(w):.3f} cpu med {median(c):.4f}",flush=True)
