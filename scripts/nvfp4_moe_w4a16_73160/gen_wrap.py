import sys
D=sys.argv[1]
src=open(D+"/orig.cu").read()
body=src[src.index('#include "nvfp4_moe_w4a16.cuh"'):].replace("get_device_index()","get_device()")
head='''#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/headeronly/core/ScalarType.h>
namespace torch::stable { using Tensor = at::Tensor; }
#define STD_TORCH_CHECK TORCH_CHECK
static inline cudaStream_t get_current_cuda_stream(int dev) { return at::cuda::getCurrentCUDAStream(dev).stream(); }
'''
tail='''
TORCH_LIBRARY_FRAGMENT(_moe_C, m) {
  m.def("nvfp4_moe_w4a16(Tensor! out, Tensor hidden_states, Tensor topk_ids, Tensor topk_weights, Tensor w13, Tensor w13_scale, Tensor w13_alpha, Tensor w2, Tensor w2_scale, Tensor w2_alpha, Tensor! workspace) -> ()");
}
TORCH_LIBRARY_IMPL(_moe_C, CUDA, m) { m.impl("nvfp4_moe_w4a16", &nvfp4_moe_w4a16); }
'''
open(D+"/wrap.cu","w").write(head+body+tail)
