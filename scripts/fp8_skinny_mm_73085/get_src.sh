#!/bin/bash
# usage: get_src.sh <vllm checkout with pull/73085/head fetched as pr73085>
# pulls the PR kernel + bench + test, writes wrap.cu (same pick_config/dispatch, at::Tensor front end)
set -e
R=$1; D=$(cd "$(dirname "$0")" && pwd)
git -C "$R" show pr73085:csrc/quantization/w8a8/fp8_skinny/fp8_skinny_mm.cuh > "$D/fp8_skinny_mm.cuh"
git -C "$R" show pr73085:csrc/quantization/w8a8/fp8_skinny/fp8_skinny_mm.cu > "$D/orig.cu"
git -C "$R" show pr73085:benchmarks/kernels/benchmark_fp8_skinny_mm.py > "$D/bench.py"
git -C "$R" show pr73085:tests/kernels/quantization/test_fp8_skinny_mm.py \
  | sed 's/or not hasattr(torch.ops._C, "fp8_skinny_mm")/or False/' > "$D/test_skinny_local.py"
python3 "$D/gen_wrap.py" "$D"
