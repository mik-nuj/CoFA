#!/usr/bin/env bash
set -euo pipefail

# Template runner for checking CoFA on 4 tasks with 40 demonstrations.
# Set the DATA_* variables below from the command line or edit them locally.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODE="${MODE:-smoke}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.6}"

RUN_ROOT="${RUN_ROOT:-./cofa_runs/4task_40_${MODE}}"
DATA_LOADER_WORKERS="${DATA_LOADER_WORKERS:-0}"
BATCH_SIZE="${BATCH_SIZE:-128}"
HORIZON="${HORIZON:-5}"
FORCE_HISTORY_LENGTH="${FORCE_HISTORY_LENGTH:-1}"
NUM_EXPERTS="${NUM_EXPERTS:-2}"
FUTURE_FLOW_LOSS_WEIGHT="${FUTURE_FLOW_LOSS_WEIGHT:-0.5}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
SAVE_START_STEP="${SAVE_START_STEP:-10000}"
LOG_INTERVAL="${LOG_INTERVAL:-100}"
ONLY="${ONLY:-all}"

: "${DATA_USB_40:?Set DATA_USB_40}"
: "${DATA_BOX_40:?Set DATA_BOX_40}"
: "${DATA_WIPING_40:?Set DATA_WIPING_40}"
: "${DATA_BNC_40:?Set DATA_BNC_40}"

if [[ "${MODE}" == "smoke" ]]; then
  BATCH_SIZE="${SMOKE_BATCH_SIZE:-8}"
  DATA_LOADER_WORKERS="${SMOKE_DATA_LOADER_WORKERS:-0}"
  STEPS_OVERRIDE="${SMOKE_STEPS:-3}"
  SAVE_INTERVAL="${SMOKE_SAVE_INTERVAL:-0}"
  SAVE_START_STEP="${SMOKE_SAVE_START_STEP:-999999}"
  LOG_INTERVAL="${SMOKE_LOG_INTERVAL:-1}"
elif [[ "${MODE}" == "full" ]]; then
  STEPS_OVERRIDE=""
else
  echo "Unknown MODE=${MODE}. Expected smoke or full." >&2
  exit 2
fi

should_run() {
  local label="$1"
  [[ "${ONLY}" == "all" || "${ONLY}" == "${label}" ]]
}

run_one() {
  local task="$1"
  local size="$2"
  local data_dir="$3"
  local full_steps="$4"
  local steps="${STEPS_OVERRIDE:-${full_steps}}"
  local save_dir="${RUN_ROOT}/${task}_${size}data"
  local label="${task}${size}"
  if ! should_run "${label}"; then
    return 0
  fi

  echo "[CoFA ${MODE}] task=${task} size=${size} steps=${steps} gpu=${CUDA_VISIBLE_DEVICES} ff_weight=${FUTURE_FLOW_LOSS_WEIGHT}"
  "${PYTHON_BIN}" "${ROOT_DIR}/scripts/train_cofa.py" \
    --data-dir "${data_dir}" \
    --save-dir "${save_dir}" \
    --steps "${steps}" \
    --batch-size "${BATCH_SIZE}" \
    --horizon "${HORIZON}" \
    --save-start-step "${SAVE_START_STEP}" \
    --save-interval "${SAVE_INTERVAL}" \
    --log-interval "${LOG_INTERVAL}" \
    --data-loader-workers "${DATA_LOADER_WORKERS}" \
    --arm-type both_third \
    --force-history-length "${FORCE_HISTORY_LENGTH}" \
    --num-experts "${NUM_EXPERTS}" \
    --future-flow-loss-weight "${FUTURE_FLOW_LOSS_WEIGHT}"
}

run_one usb      40 "${DATA_USB_40}"    30000
run_one box_flip 40 "${DATA_BOX_40}"    25000
run_one wiping   40 "${DATA_WIPING_40}" 50000
run_one bnc      40 "${DATA_BNC_40}"    60000
