#!/bin/bash

# General job information and output files
#SBATCH --job-name=hyperbolic_zero_shot
#SBATCH --output=/home/%u/hyperbolic_retrieval/outputs/slurm_out/hyperbolic_zero_shot_%j.txt
#SBATCH --error=/home/%u/hyperbolic_retrieval/outputs/slurm_error/hyperbolic_zero_shot_%j.txt
#SBATCH --partition=gpu
#SBATCH --account=

# Job resource information
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=5-00:00:00
#SBATCH --mem=64G
#SBATCH --nodes=1

# GPU resource information
#SBATCH --gpus=1
#SBATCH --ntasks-per-gpu=1

# ==============================================================================
# Zero-shot baseline evaluation (Euclidean, no training)
# ==============================================================================

# Activate environment
if [ -n "$PYTHON_ENV" ] && [ -f "$PYTHON_ENV" ]; then
    source "$PYTHON_ENV"
fi

# Load shared config (API keys, secrets)
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
CONFIG_FILE="$SCRIPT_DIR/config.sh"
if [ -f "$CONFIG_FILE" ]; then
    source "$CONFIG_FILE"
fi

# Set PYTHONPATH
export PYTHONPATH="${SCRIPT_DIR}/../../..:${PYTHONPATH:-}"

# Weights & Biases configuration
export WANDB_PROJECT="${WANDB_PROJECT:-hyperbolic-video-retrieval}"
export WANDB_ENTITY="${WANDB_ENTITY:-}"
export WANDB_NAME="${WANDB_NAME:-zero_shot_baseline_${SLURM_JOB_ID}}"
export WANDB_DIR="${WANDB_DIR:-/home/$USER/hyperbolic_retrieval/outputs/wandb}"
export WANDB_MODE="${WANDB_MODE:-online}"
mkdir -p "$WANDB_DIR"

# Authenticate with wandb if API key is provided
if [ -n "$WANDB_API_KEY" ]; then
    wandb login "$WANDB_API_KEY"
else
    echo "Warning: WANDB_API_KEY not set - wandb may fail to authenticate"
fi

echo "=========================================="
echo "ZERO-SHOT BASELINE EVALUATION"
echo "=========================================="
echo "Starting at: $(date)"
echo "Model path: ${MODEL_PATH}"
echo "Data root: ${DATA_ROOT}"
echo ""

# Export max samples if set (for sanity checks)
if [ -n "$MAX_EVAL_SAMPLES" ]; then
    export MAX_EVAL_SAMPLES
    echo "Max eval samples: $MAX_EVAL_SAMPLES (sanity check mode)"
    echo ""
fi

# Set output directory
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_BASE:-/home/$USER/hyperbolic_retrieval/outputs}/zero_shot_baseline}"
mkdir -p "$OUTPUT_DIR"

# Run zero-shot evaluation
python hyperbolic_code/zero_shot_baseline.py \
    --model_path "${MODEL_PATH}" \
    --anno_path "${ANNO_PATH}" \
    --data_root "${DATA_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --batch_size "${BATCH_SIZE:-8}" \
    --num_frames "${NUM_FRAMES:-32}" \
    ${MAX_EVAL_SAMPLES:+--max_samples $MAX_EVAL_SAMPLES} \
    --wandb_project "${WANDB_PROJECT}" \
    --wandb_name "${WANDB_NAME}"

echo ""
echo "Completed at: $(date)"
echo "Results saved to: $OUTPUT_DIR"
echo "=========================================="
