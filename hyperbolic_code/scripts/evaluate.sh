#!/bin/bash
# ==============================================================================
# Evaluation script for hyperbolic video-text retrieval
# ==============================================================================

set -e

# Configuration paths
MODEL_PATH="${MODEL_PATH:-/path/to/qwen2-vl-7b}"
CHECKPOINT="${CHECKPOINT:-./outputs/hyperbolic_run/checkpoint_best.pth}"
DATA_CONFIG="${DATA_CONFIG:-./data.config}"
ANNO_PATH="${ANNO_PATH:-}"
DATA_ROOT="${DATA_ROOT:-}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/eval}"

# Evaluation settings
NUM_FRAMES="${NUM_FRAMES:-32}"
BATCH_SIZE="${BATCH_SIZE:-8}"

# ==============================================================================
# Build command
# ==============================================================================

CMD="python hyperbolic_code/evaluate.py \
    --model_path ${MODEL_PATH} \
    --checkpoint ${CHECKPOINT} \
    --output_dir ${OUTPUT_DIR} \
    --num_frames ${NUM_FRAMES} \
    --batch_size ${BATCH_SIZE}"

# Add data config or direct paths
if [ -n "${DATA_CONFIG}" ] && [ -f "${DATA_CONFIG}" ]; then
    CMD="${CMD} --data_config ${DATA_CONFIG}"
elif [ -n "${ANNO_PATH}" ] && [ -n "${DATA_ROOT}" ]; then
    CMD="${CMD} --anno_path ${ANNO_PATH} --data_root ${DATA_ROOT}"
fi

# ==============================================================================
# Run evaluation
# ==============================================================================

echo "============================================================"
echo "Starting hyperbolic retrieval evaluation"
echo "============================================================"
echo "Model: ${MODEL_PATH}"
echo "Checkpoint: ${CHECKPOINT}"
echo "Output: ${OUTPUT_DIR}"
echo "============================================================"

eval ${CMD}

echo "============================================================"
echo "Evaluation completed!"
echo "============================================================"
