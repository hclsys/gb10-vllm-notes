#include "dsv41_mhc_sm120_kernels.cu"
STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops) {
  ops.def(
      "dsv41_mhc_shifted_post_pre_sm120(Tensor x, Tensor residual, "
      "Tensor post_layer_mix, Tensor comb_res_mix, Tensor fn, "
      "Tensor hc_scale, Tensor hc_base, float rms_eps, float hc_pre_eps, "
      "float hc_sinkhorn_eps, float hc_post_mult_value, int sinkhorn_repeat, "
      "Tensor? pre_mix=None, Tensor? norm_weight=None, float norm_eps=1e-6, "
      "bool capture_aux=False) -> "
      "(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)");
}
