#!/bin/bash

# General job information and output files
#SBATCH --job-name=hyperbolic_train
#SBATCH --output=/home/%u/hyperbolic_retrieval/outputs/slurm_out/hyperbolic_train_%j.txt
#SBATCH --error=/home/%u/hyperbolic_retrieval/outputs/slurm_error/hyperbolic_train_%j.txt
#SBATCH --partition=gpu
#SBATCH --account=

# Job resource information
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=5-00:00:00
#SBATCH --mem=64G
#SBATCH --nodes=1

# GPU resource information
#SBATCH --gpus=1
#SBATCH --ntasks-per-gpu=1

# ==============================================================================
# Hyperbolic video-text retrieval training and evaluation pipeline
# ==============================================================================

# Activate environment
if [ -n "$PYTHON_ENV" ] && [ -f "$PYTHON_ENV" ]; then
    source "$PYTHON_ENV"
fi

# Load shared config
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
export WANDB_NAME="${WANDB_NAME:-hyperbolic_train_${SLURM_JOB_ID}}"
export WANDB_DIR="${WANDB_DIR:-/home/$USER/hyperbolic_retrieval/outputs/wandb}"
export WANDB_MODE="${WANDB_MODE:-online}"
mkdir -p "$WANDB_DIR"

# Authenticate with wandb if API key is provided
if [ -n "$WANDB_API_KEY" ]; then
    wandb login "$WANDB_API_KEY"
else
    echo "Warning: WANDB_API_KEY not set - wandb may fail to authenticate"
fi

# Set output directory
if [ -z "$EXPERIMENT_DIR" ]; then
    EXPERIMENT_DIR="${OUTPUT_BASE:-/home/$USER/hyperbolic_retrieval/outputs}/experiments/exp_$(date +%Y%m%d_%H%M%S)"
fi

# Hyperbolic training parameters
export OUTPUT_DIR="${OUTPUT_DIR:-$EXPERIMENT_DIR/hyperbolic}"
export NUM_EPOCHS="${NUM_EPOCHS:-${HYPERBOLIC_EPOCHS:-10}}"
export BATCH_SIZE="${BATCH_SIZE:-${HYPERBOLIC_BATCH_SIZE:-8}}"
export LEARNING_RATE="${LEARNING_RATE:-${HYPERBOLIC_LR:-5e-5}}"
export NUM_FRAMES="${NUM_FRAMES:-32}"
export LOG_DIR="$OUTPUT_DIR/logs"

mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo "HYPERBOLIC VIDEO-TEXT RETRIEVAL PIPELINE"
echo "=========================================="
echo "Experiment directory: $EXPERIMENT_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "Starting at: $(date)"
echo ""
echo "Training parameters:"
echo "  Epochs: $NUM_EPOCHS"
echo "  Batch size: $BATCH_SIZE"
echo "  Learning rate: $LEARNING_RATE"
echo "  Num frames: $NUM_FRAMES"
echo ""

# Export max samples if set (for sanity checks)
if [ -n "$MAX_TRAIN_SAMPLES" ]; then
    export MAX_TRAIN_SAMPLES
    echo "Max train samples: $MAX_TRAIN_SAMPLES (sanity check mode)"
    echo ""
fi

# ========================================
# STAGE 1: Train Hyperbolic Model
# ========================================
echo "=========================================="
echo "STAGE 1: Training Hyperbolic Model"
echo "=========================================="
echo ""

python hyperbolic_code/train.py \
    --model_path "${MODEL_PATH}" \
    --anno_path "${ANNO_PATH}" \
    --data_root "${DATA_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --config "hyperbolic_code/configs/default.yaml" \
    --num_epochs "${NUM_EPOCHS}" \
    --batch_size "${BATCH_SIZE}" \
    --learning_rate "${LEARNING_RATE}" \
    --num_frames "${NUM_FRAMES}" \
    --entail_weight_cf "${ENTAIL_WEIGHT_CF:-0.2}" \
    --entail_weight_fv "${ENTAIL_WEIGHT_FV:-0.2}" \
    --entail_weight_cv "${ENTAIL_WEIGHT_CV:-0.1}" \
    --wandb_project "${WANDB_PROJECT}" \
    --run_name "${WANDB_NAME}" \
    ${MAX_TRAIN_SAMPLES:+--max_samples $MAX_TRAIN_SAMPLES}

if [ $? -ne 0 ]; then
    echo "Hyperbolic training failed"
    exit 1
fi

echo ""
echo "Hyperbolic training completed"
echo ""

# ========================================
# STAGE 2: Evaluate Hyperbolic Model
# ========================================
echo "=========================================="
echo "STAGE 2: Evaluating Hyperbolic Model"
echo "=========================================="
echo ""

export CHECKPOINT="$OUTPUT_DIR/checkpoints/checkpoint_best.pth"
export EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"

if [ ! -f "$CHECKPOINT" ]; then
    echo "Warning: Best checkpoint not found at: $CHECKPOINT"
    # Try to find latest checkpoint
    CHECKPOINT=$(ls -t "$OUTPUT_DIR/checkpoints/"*.pth 2>/dev/null | head -1)
    if [ -z "$CHECKPOINT" ]; then
        echo "No checkpoint found, skipping evaluation"
        exit 1
    fi
    echo "Using checkpoint: $CHECKPOINT"
fi

EVAL_OUTPUT_DIR="$OUTPUT_DIR/eval"
mkdir -p "$EVAL_OUTPUT_DIR"

python hyperbolic_code/evaluate.py \
    --model_path "${MODEL_PATH}" \
    --checkpoint "${CHECKPOINT}" \
    --anno_path "${ANNO_PATH}" \
    --data_root "${DATA_ROOT}" \
    --output_dir "${EVAL_OUTPUT_DIR}" \
    --batch_size "${EVAL_BATCH_SIZE}" \
    --num_frames "${NUM_FRAMES}" \
    --compute_euclidean \
    ${MAX_TRAIN_SAMPLES:+--max_samples $MAX_TRAIN_SAMPLES}

echo ""
echo "Hyperbolic evaluation completed"
echo ""

# ========================================
# Summary
# ========================================
echo "=========================================="
echo "HYPERBOLIC PIPELINE COMPLETE"
echo "=========================================="
echo "Checkpoint: $CHECKPOINT"
echo "Evaluation results: $EVAL_OUTPUT_DIR/eval_results.json"
echo "Completed at: $(date)"
echo "=========================================="
