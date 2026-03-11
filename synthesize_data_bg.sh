#!/usr/bin/env bash
set -euo pipefail

# Run Compiler-R1 data synthesis in background with nohup.
# Default mode runs both SFT and RL preprocessing sequentially.

MODE="all" # all | sft | rl
PYTHON_BIN="python3"
SFT_DATA_FILE="examples/data_preprocess/Experiment_1_2.csv"
RL_DATA_FILE="examples/data_preprocess/Experiment_1_2.csv"
LLVM_IR_DIR="examples/data_preprocess/llvmir_datasets"
SFT_OUT_DIR="./dataset/cold_start"
RL_OUT_DIR="./dataset/rl"
MAX_SAMPLES="800"
LOG_DIR="./logs/data_synthesis"

VAL_FILES=(
  "examples/data_preprocess/val-cbench.csv"
  "examples/data_preprocess/val-blas.csv"
  "examples/data_preprocess/val-chstone.csv"
  "examples/data_preprocess/val-mibench.csv"
  "examples/data_preprocess/val-npb.csv"
  "examples/data_preprocess/val-opencv.csv"
  "examples/data_preprocess/val-tensorflow.csv"
)

usage() {
  cat <<'EOF'
Usage:
  bash synthesize_data_bg.sh [options]

Options:
  --mode all|sft|rl         What to run (default: all)
  --python PATH             Python executable (default: python3)
  --llvm-ir-dir PATH        LLVM IR base directory
  --sft-data-file PATH      CSV for SFT synthesis
  --rl-data-file PATH       CSV for RL synthesis
  --sft-out-dir PATH        Output directory for SFT parquet
  --rl-out-dir PATH         Output directory for RL parquet
  --max-samples N           Max samples for SFT synthesis (default: 800)
  --log-dir PATH            Log directory (default: ./logs/data_synthesis)
  --help                    Show this help

Examples:
  bash synthesize_data_bg.sh --mode all --llvm-ir-dir ~/Compiler-R1/llvmir_datasets
  bash synthesize_data_bg.sh --mode sft --max-samples 2000
EOF
}

WORKER_MODE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    --llvm-ir-dir)
      LLVM_IR_DIR="$2"
      shift 2
      ;;
    --sft-data-file)
      SFT_DATA_FILE="$2"
      shift 2
      ;;
    --rl-data-file)
      RL_DATA_FILE="$2"
      shift 2
      ;;
    --sft-out-dir)
      SFT_OUT_DIR="$2"
      shift 2
      ;;
    --rl-out-dir)
      RL_OUT_DIR="$2"
      shift 2
      ;;
    --max-samples)
      MAX_SAMPLES="$2"
      shift 2
      ;;
    --log-dir)
      LOG_DIR="$2"
      shift 2
      ;;
    --worker)
      WORKER_MODE=1
      shift
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1"
      usage
      exit 1
      ;;
  esac
done

if [[ "$MODE" != "all" && "$MODE" != "sft" && "$MODE" != "rl" ]]; then
  echo "Invalid --mode: $MODE"
  exit 1
fi

run_sft() {
  mkdir -p "$SFT_OUT_DIR"
  "$PYTHON_BIN" -m examples.data_preprocess.compiler_autotuning_sft \
    --data_file "$SFT_DATA_FILE" \
    --llvm_ir_dir "$LLVM_IR_DIR" \
    --local_dir "$SFT_OUT_DIR" \
    --max_samples "$MAX_SAMPLES"
}

run_rl() {
  mkdir -p "$RL_OUT_DIR"
  "$PYTHON_BIN" -m examples.data_preprocess.compiler_autotuning \
    --data_file "$RL_DATA_FILE" \
    --llvm_ir_dir "$LLVM_IR_DIR" \
    --local_dir "$RL_OUT_DIR" \
    --val_files "${VAL_FILES[@]}"
}

if [[ "$WORKER_MODE" -eq 1 ]]; then
  echo "[worker] start: $(date '+%F %T')"
  echo "[worker] mode=$MODE"
  echo "[worker] python=$PYTHON_BIN"
  echo "[worker] llvm_ir_dir=$LLVM_IR_DIR"

  if [[ "$MODE" == "sft" || "$MODE" == "all" ]]; then
    echo "[worker] running SFT synthesis..."
    run_sft
    echo "[worker] SFT synthesis done."
  fi

  if [[ "$MODE" == "rl" || "$MODE" == "all" ]]; then
    echo "[worker] running RL synthesis..."
    run_rl
    echo "[worker] RL synthesis done."
  fi

  echo "[worker] finished: $(date '+%F %T')"
  exit 0
fi

mkdir -p "$LOG_DIR"
ts="$(date '+%Y%m%d_%H%M%S')"
log_file="${LOG_DIR}/synthesis_${MODE}_${ts}.log"
pid_file="${LOG_DIR}/synthesis_${MODE}_${ts}.pid"

nohup bash "$0" \
  --worker \
  --mode "$MODE" \
  --python "$PYTHON_BIN" \
  --llvm-ir-dir "$LLVM_IR_DIR" \
  --sft-data-file "$SFT_DATA_FILE" \
  --rl-data-file "$RL_DATA_FILE" \
  --sft-out-dir "$SFT_OUT_DIR" \
  --rl-out-dir "$RL_OUT_DIR" \
  --max-samples "$MAX_SAMPLES" \
  --log-dir "$LOG_DIR" \
  >"$log_file" 2>&1 &

bg_pid=$!
echo "$bg_pid" > "$pid_file"

echo "Started background synthesis."
echo "PID: $bg_pid"
echo "PID file: $pid_file"
echo "Log file: $log_file"
echo "Watch log: tail -f $log_file"
