# Tiny Qwen3-MoE: fp4 experts on disk vs the same packed weights dequantized to fp16.
import json,os,sys,torch
from safetensors.torch import save_file
def main():
    kind,qt=sys.argv[1:3]; d=f"ckpt_{qt}_{kind}"; os.makedirs(d,exist_ok=True)
    from bitsandbytes.functional import quantize_4bit,dequantize_4bit
    H,I,V,N,L=128,64,1024,4,2
    cfg=dict(architectures=["Qwen3MoeForCausalLM"],model_type="qwen3_moe",hidden_size=H,intermediate_size=H,moe_intermediate_size=I,num_hidden_layers=L,num_attention_heads=4,num_key_value_heads=2,head_dim=32,num_experts=N,num_experts_per_tok=2,decoder_sparse_step=1,mlp_only_layers=[],norm_topk_prob=True,vocab_size=V,max_position_embeddings=256,rms_norm_eps=1e-6,rope_theta=1e6,hidden_act="silu",tie_word_embeddings=False,attention_bias=False,attention_dropout=0.0,bos_token_id=1,eos_token_id=2,torch_dtype="float16")
    g=torch.Generator("cuda").manual_seed(0); r=lambda *s,k=.1:(torch.randn(s,generator=g,device="cuda")*k).half()
    sd={"model.embed_tokens.weight":r(V,H,k=1.),"lm_head.weight":r(V,H),"model.norm.weight":torch.ones(H).half()}
    for l in range(L):
        p=f"model.layers.{l}."
        for n in("input_layernorm","post_attention_layernorm"): sd[p+n+".weight"]=torch.ones(H).half()
        for n in("q_norm","k_norm"): sd[p+f"self_attn.{n}.weight"]=torch.ones(32).half()
        for n,s in(("q_proj",(128,H)),("k_proj",(64,H)),("v_proj",(64,H)),("o_proj",(H,128))): sd[p+f"self_attn.{n}.weight"]=r(*s)
        sd[p+"mlp.gate.weight"]=r(N,H)
        for e in range(N):
            for n,s in(("gate_proj",(I,H)),("up_proj",(I,H)),("down_proj",(H,I))):
                k=p+f"mlp.experts.{e}.{n}.weight"; q,st=quantize_4bit(r(*s,k=.5),quant_type=qt)
                if kind=="ref": sd[k]=dequantize_4bit(q,st).half()
                else:
                    sd[k]=q
                    for a,b in st.as_dict(packed=True).items(): sd[k+"."+a]=b
    if kind=="q": cfg["quantization_config"]=dict(quant_method="bitsandbytes",load_in_4bit=True,load_in_8bit=False,bnb_4bit_quant_type=qt,bnb_4bit_compute_dtype="float16",bnb_4bit_use_double_quant=False,llm_int8_skip_modules=["self_attn","gate","lm_head"])
    save_file({k:v.contiguous().cpu() for k,v in sd.items()},d+"/model.safetensors",metadata={"format":"pt"}); json.dump(cfg,open(d+"/config.json","w"))
    torch.cuda.empty_cache()
    from vllm import LLM,SamplingParams
    llm=LLM(d,skip_tokenizer_init=True,dtype="float16",max_model_len=128,max_num_seqs=1,gpu_memory_utilization=0.05,kv_cache_memory_bytes=64<<20,enforce_eager=True,enable_prefix_caching=False)
    out=llm.generate([{"prompt_token_ids":x} for x in([1,5,3,8,6],[8,6,9,15],[100,200,300],[7,77,777,70])],SamplingParams(temperature=0,max_tokens=16,ignore_eos=True,detokenize=False))
    print("TOKENS",json.dumps([list(o.outputs[0].token_ids) for o in out]))
if __name__=="__main__": main()
