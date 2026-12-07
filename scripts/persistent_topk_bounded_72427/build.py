import sys, os, glob, torch
from torch.utils.cpp_extension import load
d = sys.argv[1]; S = os.path.dirname(os.path.abspath(__file__)); C = f"{S}/{d}/csrc"
load(name=f"hcltk_{d}", sources=[f"{S}/{d}/binding.cpp", f"{C}/attention/dsa/topk/topk.cu", f"{C}/attention/dsa/topk/top_k_per_row.cu"] + sorted(glob.glob(f"{C}/attention/dsa/topk/bounded_radix_topk_k*.cu")),
     extra_include_paths=[C, f"{C}/attention/dsa/topk"],
     extra_cflags=["-O3", "-std=c++17"],
     extra_cuda_cflags=["-O3", "-std=c++17", "-gencode=arch=compute_121a,code=sm_121a", "--expt-relaxed-constexpr", "-DUSE_CUDA"],
     build_directory=f"{S}/{d}/b2", is_python_module=False, verbose=False)
print("built", d)
