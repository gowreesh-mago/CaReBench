#!/bin/bash
# ==============================================================================
# Training script for hyperbolic video-text retrieval
# ==============================================================================

set -e

# Configuration paths (use environment variables or defaults)
MODEL_PATH="${MODEL_PATH:-/path/to/qwen2-vl-7b}"
DATA_CONFIG="${DATA_CONFIG:-./data.config}"
ANNO_PATH="${ANNO_PATH:-}"
DATA_ROOT="${DATA_ROOT:-}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/hyperbolic_run}"
CONFIG="${CONFIG:-hyperbolic_code/configs/default.yaml}"

# Training hyperparameters
NUM_EPOCHS="${NUM_EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LEARNING_RATE="${LEARNING_RATE:-5e-5}"
NUM_FRAMES="${NUM_FRAMES:-32}"

# Optional arguments
MAX_SAMPLES="${MAX_SAMPLES:-}"  # Empty for full dataset
RESUME="${RESUME:-}"  # Path to checkpoint or empty
WANDB_PROJECT="${WANDB_PROJECT:-hyperbolic-retrieval}"
RUN_NAME="${RUN_NAME:-}"

# ==============================================================================
# Build command
# ==============================================================================

CMD="python hyperbolic_code/train.py \
    --model_path ${MODEL_PATH} \
    --output_dir ${OUTPUT_DIR} \
    --config ${CONFIG} \
    --num_epochs ${NUM_EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --learning_rate ${LEARNING_RATE} \
    --num_frames ${NUM_FRAMES} \
    --wandb_project ${WANDB_PROJECT}"

# Add data config or direct paths
if [ -n "${DATA_CONFIG}" ] && [ -f "${DATA_CONFIG}" ]; then
    CMD="${CMD} --data_config ${DATA_CONFIG}"
elif [ -n "${ANNO_PATH}" ] && [ -n "${DATA_ROOT}" ]; then
    CMD="${CMD} --anno_path ${ANNO_PATH} --data_root ${DATA_ROOT}"
fi

# Add optional arguments
if [ -n "${MAX_SAMPLES}" ]; then
    CMD="${CMD} --max_samples ${MAX_SAMPLES}"
fi

if [ -n "${RESUME}" ]; then
    CMD="${CMD} --resume ${RESUME}"
fi

if [ -n "${RUN_NAME}" ]; then
    CMD="${CMD} --run_name ${RUN_NAME}"
fi

# ==============================================================================
# Run training
# ==============================================================================

echo "============================================================"
echo "Starting hyperbolic video-text retrieval training"
echo "============================================================"
echo "Model: ${MODEL_PATH}"
echo "Output: ${OUTPUT_DIR}"
echo "Config: ${CONFIG}"
echo "Epochs: ${NUM_EPOCHS}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Learning Rate: ${LEARNING_RATE}"
if [ -n "${MAX_SAMPLES}" ]; then
    echo "Max Samples: ${MAX_SAMPLES}"
fi
if [ -n "${RESUME}" ]; then
    echo "Resuming from: ${RESUME}"
fi
echo "============================================================"

eval ${CMD}

echo "============================================================"
echo "Training completed!"
echo "============================================================"
