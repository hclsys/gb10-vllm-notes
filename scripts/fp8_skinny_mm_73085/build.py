import os, torch
from torch.utils.cpp_extension import load
d=os.path.dirname(os.path.abspath(__file__))
load(name="skinny_t_ext", sources=[d+"/wrap.cu"], extra_cuda_cflags=["-O3","-gencode=arch=compute_121a,code=sm_121a","-std=c++20"], build_directory=d+"/build", is_python_module=False, extra_cflags=["-std=c++20"], verbose=False)
print("built", torch.ops.skinny_t.fp8_skinny_mm)
