#!/usr/bin/env bash
set -euo pipefail

VIDEO_PATH="${VIDEO_PATH:-Qwen3-VL-Nav}"
TOTAL_CHUNKS="${1:-${TOTAL_CHUNKS:-1}}"
IDX_START="${2:-${IDX_START:-0}}"
GPU_LIST="${3:-${GPU_LIST:-${GPU_IDS:-${GPU_ID:-0}}}}"
PYTHON_BIN="${PYTHON_BIN:-python}"
SERVER_HOST="${SERVER_HOST:-${QWENVL_SERVER_HOST:-127.0.0.1}}"
PORT="${PORT:-${QWENVL_SERVER_PORT:-6694}}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-${QWENVL_MAX_NEW_TOKENS:-128}}"
NUM_VIDEO_FRAMES="${NUM_VIDEO_FRAMES:-${QWENVL_NUM_VIDEO_FRAMES:-8}}"
SERVER_WAIT_TIMEOUT="${SERVER_WAIT_TIMEOUT:-${QWENVL_SERVER_WAIT_TIMEOUT:-300}}"

infer_visible_gpus() {
    if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != "NoDevFiles" ]]; then
        echo "${CUDA_VISIBLE_DEVICES}"
    elif command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd, -
    else
        echo "0"
    fi
}

if [[ "${GPU_LIST}" == "all" ]]; then
    GPU_LIST="$(infer_visible_gpus)"
fi

IFS=',' read -r -a RAW_GPULIST <<< "${GPU_LIST}"
GPULIST=()
for gpu_id in "${RAW_GPULIST[@]}"; do
    gpu_id="${gpu_id//[[:space:]]/}"
    if [[ -n "${gpu_id}" ]]; then
        GPULIST+=("${gpu_id}")
    fi
done

CHUNKS=${#GPULIST[@]}
if [[ "${CHUNKS}" -eq 0 ]]; then
    echo "No GPU ids provided." >&2
    exit 1
fi

SERVER_PORTS=()
for IDX in "${!GPULIST[@]}"; do
    SERVER_PORTS+=("$((PORT + IDX))")
done
SERVER_PORTS_CSV="$(IFS=,; echo "${SERVER_PORTS[*]}")"

PIDS=()
cleanup() {
    local exit_code=$?
    trap - INT TERM EXIT
    if [[ "${#PIDS[@]}" -gt 0 ]]; then
        echo "Stopping eval processes: ${PIDS[*]}"
        kill -TERM "${PIDS[@]}" 2>/dev/null || true
        sleep 1
        kill -KILL "${PIDS[@]}" 2>/dev/null || true
        wait "${PIDS[@]}" 2>/dev/null || true
    fi
    exit "${exit_code}"
}
trap cleanup INT TERM EXIT

for IDX in "${!GPULIST[@]}"; do
    CHUNK_IDX=$((IDX + IDX_START))
    SERVER_PORT="${SERVER_PORTS[$IDX]}"
    echo "Total Chunks: ${TOTAL_CHUNKS}, Local Chunks: ${CHUNKS}, Chunk Index: ${CHUNK_IDX}, GPU: ${GPULIST[$IDX]}, Server: ${SERVER_HOST}:${SERVER_PORT}"

    CUDA_VISIBLE_DEVICES="${GPULIST[$IDX]}" \
    QWENVL_SERVER_HOST="${SERVER_HOST}" \
    QWENVL_SERVER_PORT="${SERVER_PORT}" \
    QWENVL_SERVER_PORTS="${SERVER_PORTS_CSV}" \
    QWENVL_MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
    QWENVL_NUM_VIDEO_FRAMES="${NUM_VIDEO_FRAMES}" \
    QWENVL_SERVER_WAIT_TIMEOUT="${SERVER_WAIT_TIMEOUT}" \
    "${PYTHON_BIN}" run.py \
        --exp-config vlnce_baselines/config/r2r_baselines/qwenvl.yaml \
        --run-type eval \
        --num-chunks "${TOTAL_CHUNKS}" \
        --chunk-idx "${CHUNK_IDX}" \
        EVAL_CKPT_PATH_DIR "${VIDEO_PATH}" \
        EVAL.QWENVL_SERVER_HOST "${SERVER_HOST}" \
        EVAL.QWENVL_SERVER_PORT "${SERVER_PORT}" \
        EVAL.QWENVL_SERVER_PORTS "[${SERVER_PORTS_CSV}]" \
        EVAL.QWENVL_SERVER_WAIT_TIMEOUT "${SERVER_WAIT_TIMEOUT}" \
        EVAL.QWENVL_MAX_NEW_TOKENS "${MAX_NEW_TOKENS}" \
        EVAL.QWENVL_NUM_VIDEO_FRAMES "${NUM_VIDEO_FRAMES}" &
    PIDS+=("$!")
done

wait "${PIDS[@]}"
PIDS=()
trap - INT TERM EXIT
