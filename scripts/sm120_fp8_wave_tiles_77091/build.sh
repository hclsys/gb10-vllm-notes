set -e
cd "$(dirname "$0")"
S=${VENV:?set VENV}/lib/python3.14/site-packages/torch
C=$PWD/cutlass-4.8.1
nice /usr/local/cuda/bin/nvcc -shared -o tiles.so tiles.cu -DCUTLASS_ENABLE_DIRECT_CUDA_DRIVER_CALL=1 -DTORCH_TARGET_VERSION=0x020B000000000000ULL -DUSE_CUDA -DENABLE_FP8 -DENABLE_SCALED_MM_SM120=1 --expt-relaxed-constexpr --expt-extended-lambda -O2 -DNDEBUG -std=c++20 -Xcompiler=-fPIC -Xcudafe --diag_suppress=cc_clobber_ignored -gencode arch=compute_120f,code=sm_120f \
 -Isrc/csrc -I$C/include -I$C/tools/util/include -isystem $S/include -isystem $S/include/torch/csrc/api/include -L$S/lib -ltorch -ltorch_cpu -ltorch_cuda -lc10
