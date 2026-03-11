#!/bin/bash
set -e

# Single-GPU vLLM serve script for local baseline testing.
# Override MODEL_NAME if you want to serve a local checkpoint.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-1.5B-Instruct}"
export PORT="${PORT:-8001}"

vllm serve "$MODEL_NAME" \
  --served-model-name agent \
  --port "$PORT" \
  --tensor-parallel-size 1
