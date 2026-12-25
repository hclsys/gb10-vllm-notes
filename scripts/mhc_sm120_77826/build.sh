: "${VENV:?set VENV to the vLLM venv}"; set -e; cd "$(dirname "$0")"
PI=$($VENV/bin/python -c "import sysconfig;print(sysconfig.get_paths()['include'])")
S=$VENV/lib/python3.14/site-packages/torch
nice /usr/local/cuda/bin/nvcc -shared -o op.so op.cu -DTORCH_TARGET_VERSION=0x020B000000000000ULL -DUSE_CUDA --expt-relaxed-constexpr --expt-extended-lambda -O2 -DNDEBUG -std=c++20 -Xcompiler=-fPIC -gencode arch=compute_120f,code=sm_120f -Isrc_pr/csrc -I$PI -isystem $S/include -isystem $S/include/torch/csrc/api/include -L$S/lib -ltorch -ltorch_cpu -ltorch_cuda -lc10
