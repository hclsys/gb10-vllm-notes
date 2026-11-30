#!/bin/bash
# Marlin vs Humming (vs CuTe-DSL) for a weight-only NVFP4 model, A/B/B/A, fresh server per arm.
# usage: run.sh <model path> [arm ...]   default arms: marlin humming humming marlin
# needs: vllm on PATH via python -m, humming-kernels
M=$1; shift; ARMS=${*:-"marlin humming humming marlin"}
for arm in $ARMS; do
  python -m vllm.entrypoints.cli.main serve $M --served-model-name m --max-model-len 8192 --max-num-seqs 16 \
    --gpu-memory-utilization 0.6 --no-enable-prefix-caching --linear-backend $arm --port 8993 > srv_$arm.log 2>&1 &
  sp=$!
  until curl -sf localhost:8993/health >/dev/null; do kill -0 $sp || exit 1; sleep 3; done
  echo "$arm | $(grep -m1 -oE 'Using [A-Za-z0-9]+ for NVFP4 GEMM' srv_$arm.log) | $(python probe.py | tail -1)"
  kill $sp; wait $sp 2>/dev/null; sleep 15
done
