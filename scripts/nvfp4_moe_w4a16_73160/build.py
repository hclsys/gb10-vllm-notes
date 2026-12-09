import os, torch
from torch.utils.cpp_extension import load
d=os.path.dirname(os.path.abspath(__file__))
load(name="nvfp4_w4a16_ext", sources=[d+"/wrap.cu"], extra_cflags=["-std=c++20","-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"], extra_cuda_cflags=["-O3","-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK","-gencode=arch=compute_121f,code=sm_121f","-std=c++20"], build_directory=d+"/build", is_python_module=False, extra_ldflags=["-L/usr/local/cuda-13.0/lib64"], verbose=False)
print("built")
