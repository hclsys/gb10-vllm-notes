#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
void persistent_topk(const torch::stable::Tensor& logits,
                     const torch::stable::Tensor& lengths,
                     torch::stable::Tensor& output,
                     torch::stable::Tensor& workspace, int64_t k,
                     int64_t max_seq_len);
STABLE_TORCH_LIBRARY(hcltk_$d, m) {
  m.def("persistent_topk(Tensor logits, Tensor lengths, Tensor! output, Tensor! workspace, int k, int max_seq_len) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(hcltk_$d, CUDA, m) {
  m.impl("persistent_topk", TORCH_BOX(&persistent_topk));
}
