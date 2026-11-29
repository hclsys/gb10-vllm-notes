#!/bin/bash
# vllm #70273: NVFP4 server hangs / IMAs when another process on the same GPU is busy.
# usage: run.sh <Muse-Glimmer-30B-NVFP4 path> <bge-m3 path> [extra muse serve args, e.g. --no-async-scheduling]
# needs: vllm on PATH (python -m vllm.entrypoints.cli.main), aiohttp
M=$1; E=$2; shift 2; X="$*"
python -m vllm.entrypoints.cli.main serve $E --served-model-name bge-m3 --gpu-memory-utilization 0.04 --enforce-eager --port 8990 > srv_bge.log 2>&1 &
bp=$!
until curl -sf localhost:8990/health >/dev/null; do kill -0 $bp || exit 1; sleep 3; done
python -m vllm.entrypoints.cli.main serve $M --served-model-name muse --max-model-len 65536 --max-num-seqs 32 \
  --gpu-memory-utilization 0.65 --kv-cache-dtype fp8 --port 8991 $X > srv_muse.log 2>&1 &
mp=$!
until curl -sf localhost:8991/health >/dev/null; do kill -0 $mp || exit 1; sleep 3; done
timeout 2400 python -m vllm.entrypoints.cli.main bench serve --backend openai-chat --endpoint /v1/chat/completions \
  --base-url http://127.0.0.1:8991 --model muse --tokenizer $M --dataset-name random --random-input-len 14336 \
  --random-output-len 1024 --random-range-ratio 0 --ignore-eos --max-concurrency 32 --num-prompts 32 --request-rate inf > bench.log 2>&1 &
bpid=$!
python emb.py 512 64          # 512 embedding reqs at c64 on the 2nd process while the bench runs
wait $bpid; echo "bench rc=$? (124 = hang)"; grep -E "Successful requests|Output token throughput" bench.log
echo "IMA lines: $(grep -c 'illegal memory access' srv_muse.log)"
kill $mp $bp
