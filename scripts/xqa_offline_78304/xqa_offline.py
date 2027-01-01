# FlashInfer decode through the call vLLM uses, no prebuilt packages, no network, empty JIT cache.
import offline_fi, time, sys, torch, flashinfer
from flashinfer.decode import trtllm_batch_decode_with_kv_cache as dec
torch.manual_seed(0); B,L,P,D=4,256,16,128; dt=torch.bfloat16
H,K=int(sys.argv[1]),int(sys.argv[2])
k=torch.randn(B,L,K,D,device="cuda",dtype=dt); v=torch.randn_like(k); q=torch.randn(B,H,D,device="cuda",dtype=dt)
n=B*L//P; pool=torch.stack([k,v]).view(2,n,P,K,D).permute(1,0,3,2,4).contiguous()  # page,2,heads,tokens,dim
tab=torch.arange(n,device="cuda",dtype=torch.int32).view(B,-1); lens=torch.full((B,),L,device="cuda",dtype=torch.uint32)
ws=torch.zeros(256<<20,dtype=torch.uint8,device="cuda"); t=time.time()
o=dec(q,pool,ws,tab,lens,L,bmm1_scale=D**-.5,bmm2_scale=1.0,kv_layout="HND"); torch.cuda.synchronize(); t=time.time()-t
r=H//K; kk,vv=(x.float().repeat_interleave(r,2) for x in (k,v))
a=(torch.einsum("bhd,blhd->bhl",q.float(),kk)*D**-.5).softmax(-1); ref=torch.einsum("bhl,blhd->bhd",a,vv)
print(f"heads {H}/{K} max err {(o.float().view_as(ref)-ref).abs().max():.4f} first call {t:.1f}s http tries {len(offline_fi.calls)}")
