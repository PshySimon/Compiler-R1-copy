#!/bin/bash
set -e

# Single-GPU baseline evaluation using autophase features.
# Override variables from the environment when needed.

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-1.5B-Instruct}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
TEST_BASE_DIR="${TEST_BASE_DIR:-examples/data_preprocess/llvmir_datasets/after_cleaned_test}"
RAW_TOOL_PATH="${RAW_TOOL_PATH:-agent_r1/tool/tools/comiler_autotuning/raw_tool}"
NUM_WORKERS="${NUM_WORKERS:-1}"
MAX_LENGTH="${MAX_LENGTH:-256}"
OUTPUT_TABLE="${OUTPUT_TABLE:-baseline_autophase_results.txt}"
OUTPUT_PLOT="${OUTPUT_PLOT:-baseline_autophase_results.png}"

DATASETS=(
  "cbench-v1"
  "blas-v0"
  "mibench-v1"
  "chstone-v0"
  "tensorflow-v0"
  "npb-v0"
  "opencv-v0"
)

python3 evaluate_sft_batch_autophase.py \
  --model_path "$MODEL_PATH" \
  --base_model "$BASE_MODEL" \
  --test_base_dir "$TEST_BASE_DIR" \
  --raw_tool_path "$RAW_TOOL_PATH" \
  --datasets "${DATASETS[@]}" \
  --num_answers_list 1 \
  --max_length "$MAX_LENGTH" \
  --num_workers "$NUM_WORKERS" \
  --output_table "$OUTPUT_TABLE" \
  --output_plot "$OUTPUT_PLOT"
