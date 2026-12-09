import torch, os
torch.ops.load_library([os.path.join(os.path.dirname(os.path.abspath(__file__)),"build",f) for f in os.listdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),"build")) if f.endswith(".so")][0])
from vllm import _custom_ops as ops
def fp8_skinny_mm(a,b,a_scale,b_scale,bias=None):
    out=torch.empty(a.shape[0],b.shape[0],dtype=torch.bfloat16,device=a.device)
    torch.ops.skinny_t.fp8_skinny_mm(out,a,b,a_scale,b_scale,bias); return out
ops.fp8_skinny_mm=fp8_skinny_mm
