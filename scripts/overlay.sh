#!/bin/bash
# Run a vLLM commit (e.g. a PR head) on GB10 without building it.
# Python files come from the commit, compiled .so files from a local build,
# anything still missing from a nightly wheel install.
# usage: overlay.sh <vllm git dir> <commit> <out dir> <built vllm source tree> <venv>
# then:  PYTHONPATH=<out dir> <venv>/bin/python -m vllm.entrypoints.cli.main ...
set -e
GIT=$1; SHA=$2; OUT=$3; BUILT=$4; VENV=$5
mkdir -p "$OUT"
git -C "$GIT" archive "$SHA" vllm tests | tar -x -C "$OUT"
rsync -a --ignore-existing --exclude __pycache__ --include "*/" --include "*.so" --exclude "*" "$BUILT/vllm/" "$OUT/vllm/"
rsync -a --ignore-existing --exclude __pycache__ "$VENV"/lib/python3.*/site-packages/vllm/ "$OUT/vllm/"
