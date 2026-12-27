// Every tile #77091 can pick, one index each, plus its real dispatch (-1).
// bf16 out, no bias.
#include <torch/csrc/stable/library.h>
#include "quantization/w8a8/cutlass/c3x/scaled_mm_sm120_fp8_dispatch.cuh"
#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp"
using T = torch::stable::Tensor;
using I = cutlass::float_e4m3_t;
using O = cutlass::bfloat16_t;
#define RUN(cfg)                                                             \
  vllm::cutlass_gemm_caller<                                                 \
      typename vllm::cfg<I, O, vllm::c3x::ScaledEpilogue>::Cutlass3xGemm>(out, a, b, sa, sb)
void mm(T out, T a, T b, T sa, T sb, int64_t cfg) {
  switch (cfg) {
    case -1:
      vllm::cutlass_gemm_sm120_fp8_dispatch<I, O, vllm::c3x::ScaledEpilogue>(out, a, b, sa, sb);
      break;
    case 0: RUN(sm120_fp8_config_M16_N32); break;
    case 1: RUN(sm120_fp8_config_M16); break;
    case 2: RUN(sm120_fp8_config_M32_N32); break;
    case 3: RUN(sm120_fp8_config_M32); break;
    case 4: RUN(sm120_fp8_config_M64); break;
    case 5: RUN(sm120_fp8_config_M64_N128); break;
    case 6: RUN(sm120_fp8_config_default); break;
    case 7: RUN(sm120_fp8_config_large); break;
  }
}
STABLE_TORCH_LIBRARY(tiles77091, m) {
  m.def("mm(Tensor(a!) out, Tensor a, Tensor b, Tensor sa, Tensor sb, int cfg) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(tiles77091, CUDA, m) { m.impl("mm", TORCH_BOX(&mm)); }
