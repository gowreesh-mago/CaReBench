#!/bin/bash
# ==============================================================================
# Master script to run hyperbolic video-text retrieval experiments on SLURM
# ==============================================================================
# Supports both sanity check (limited samples) and full runs
#
# USAGE:
#   bash run_experiments.sh sanity          # Quick test (~30 min, limited samples)
#   bash run_experiments.sh full            # Full experiment (~1-2 days)
#   bash run_experiments.sh sanity test1    # Sanity check with custom name
#
# CONFIGURE WANDB (optional):
#   export WANDB_PROJECT="my-project"
#   export WANDB_ENTITY="my-team"
#   export WANDB_MODE="offline"
#   bash run_experiments.sh sanity
#
# OVERRIDE HYPERPARAMETERS (optional):
#   export HYPERBOLIC_EPOCHS=20
#   export HYPERBOLIC_LR=1e-4
#   bash run_experiments.sh full
# ==============================================================================

set -e  # Exit on error

# ============================================================================
# LOAD SHARED CONFIG (API keys, secrets)
# ============================================================================

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
CONFIG_FILE="$SCRIPT_DIR/config.sh"
if [ -f "$CONFIG_FILE" ]; then
    source "$CONFIG_FILE"
else
    echo "Warning: config.sh not found at $CONFIG_FILE"
    echo "Create it from the template: cp config.sh.example config.sh"
fi

# ============================================================================
# CONFIGURATION - EDIT THESE PATHS FOR YOUR SETUP (or set in config.sh)
# ============================================================================

# Paths (can be overridden in config.sh)
MODEL_PATH="${MODEL_PATH:-/path/to/qwen2-vl-7b}"
DATA_ROOT="${DATA_ROOT:-/path/to/video/root}"
ANNO_PATH="${ANNO_PATH:-/path/to/annotations.json}"
OUTPUT_BASE="${OUTPUT_BASE:-/home/$USER/hyperbolic_retrieval/outputs}"
SLURM_OUT_DIR="${SLURM_OUT_DIR:-$OUTPUT_BASE/slurm_out}"
SLURM_ERROR_DIR="${SLURM_ERROR_DIR:-$OUTPUT_BASE/slurm_error}"
WANDB_DIR="${WANDB_DIR:-$OUTPUT_BASE/wandb}"

# SLURM configuration
PARTITION="${PARTITION:-gpu}"
ACCOUNT="${ACCOUNT:-}"

# Python environment
PYTHON_ENV="${PYTHON_ENV:-/path/to/conda/env/bin/activate}"

# Wandb configuration
WANDB_API_KEY="${WANDB_API_KEY:-}"
WANDB_PROJECT="${WANDB_PROJECT:-hyperbolic-video-retrieval}"
WANDB_ENTITY="${WANDB_ENTITY:-}"
WANDB_MODE="${WANDB_MODE:-online}"

# Training parameters (can be overridden)
HYPERBOLIC_EPOCHS="${HYPERBOLIC_EPOCHS:-10}"
HYPERBOLIC_BATCH_SIZE="${HYPERBOLIC_BATCH_SIZE:-8}"
HYPERBOLIC_LR="${HYPERBOLIC_LR:-5e-5}"
NUM_FRAMES="${NUM_FRAMES:-32}"
ENTAIL_WEIGHT_CF="${ENTAIL_WEIGHT_CF:-0.2}"
ENTAIL_WEIGHT_FV="${ENTAIL_WEIGHT_FV:-0.2}"
ENTAIL_WEIGHT_CV="${ENTAIL_WEIGHT_CV:-0.1}"

# ============================================================================
# COMMAND LINE ARGUMENTS
# ============================================================================

MODE="${1:-sanity}"  # sanity or full
RUN_NAME="${2:-}"    # optional run name suffix

# ============================================================================
# DISPLAY HEADER
# ============================================================================

echo "============================================================================"
echo "HYPERBOLIC VIDEO-TEXT RETRIEVAL EXPERIMENTS - MASTER LAUNCHER"
echo "============================================================================"
echo ""
echo "Mode: $MODE"
echo ""

if [ "$MODE" = "sanity" ]; then
    echo "SANITY CHECK MODE"
    echo "   - Limited samples for quick testing"
    echo "   - Zero-shot baseline: 500 samples (~5 min)"
    echo "   - Hyperbolic: 1000 train samples, 3 epochs (~30 min)"
    echo "   - Total time: ~40 minutes"
    echo ""

    # Sanity check parameters
    MAX_EVAL_SAMPLES=500
    MAX_TRAIN_SAMPLES=1000
    HYPERBOLIC_EPOCHS_RUN=3

elif [ "$MODE" = "full" ]; then
    echo "FULL EXPERIMENT MODE"
    echo "   - All samples, full training"
    echo "   - Zero-shot baseline: Full test set (~2 hours)"
    echo "   - Hyperbolic: $HYPERBOLIC_EPOCHS epochs (~1-2 days)"
    echo "   - Total time: ~1-2 days"
    echo ""

    # Full run parameters
    MAX_EVAL_SAMPLES=""
    MAX_TRAIN_SAMPLES=""
    HYPERBOLIC_EPOCHS_RUN=$HYPERBOLIC_EPOCHS

else
    echo "ERROR: Invalid mode '$MODE'"
    echo ""
    echo "Usage: bash run_experiments.sh [MODE] [RUN_NAME]"
    echo ""
    echo "MODE:"
    echo "  sanity  - Quick sanity check with limited samples (default)"
    echo "  full    - Full experiment with all data"
    echo ""
    echo "RUN_NAME: (optional)"
    echo "  Custom suffix for experiment directory"
    echo ""
    echo "Examples:"
    echo "  bash run_experiments.sh sanity"
    echo "  bash run_experiments.sh full"
    echo "  bash run_experiments.sh full baseline_v1"
    echo ""
    exit 1
fi

# ============================================================================
# VERIFY PATHS
# ============================================================================

echo "Verifying paths..."

if [ ! -d "$DATA_ROOT" ] && [ "$DATA_ROOT" != "/path/to/video/root" ]; then
    echo "Warning: DATA_ROOT not found at $DATA_ROOT"
fi

if [ ! -f "$ANNO_PATH" ] && [ "$ANNO_PATH" != "/path/to/annotations.json" ]; then
    echo "Warning: ANNO_PATH not found at $ANNO_PATH"
fi

if [ "$MODEL_PATH" = "/path/to/qwen2-vl-7b" ]; then
    echo "Warning: MODEL_PATH is default value - please set it in config.sh"
fi

echo "Path verification complete (check warnings above)"
echo ""

# ============================================================================
# CREATE OUTPUT DIRECTORIES
# ============================================================================

mkdir -p "$SLURM_OUT_DIR"
mkdir -p "$SLURM_ERROR_DIR"
mkdir -p "$WANDB_DIR"

# Create experiment directory
DATETIME=$(date +%Y%m%d_%H%M%S)
if [ -n "$RUN_NAME" ]; then
    EXPERIMENT_ID="${MODE}_${RUN_NAME}_${DATETIME}"
else
    EXPERIMENT_ID="${MODE}_${DATETIME}"
fi

EXPERIMENT_DIR="$OUTPUT_BASE/experiments/$EXPERIMENT_ID"
mkdir -p "$EXPERIMENT_DIR"

echo "Experiment ID: $EXPERIMENT_ID"
echo "Output directory: $EXPERIMENT_DIR"
echo ""

# ============================================================================
# DISPLAY CONFIGURATION
# ============================================================================

echo "Configuration:"
echo "  Model: $MODEL_PATH"
echo "  Data root: $DATA_ROOT"
echo "  Annotations: $ANNO_PATH"
echo "  Output: $EXPERIMENT_DIR"
echo "  Python env: $PYTHON_ENV"
echo "  Partition: $PARTITION"
echo ""
echo "  Hyperbolic: $HYPERBOLIC_EPOCHS_RUN epochs, batch=$HYPERBOLIC_BATCH_SIZE, lr=$HYPERBOLIC_LR"
echo "  Entailment weights: CF=$ENTAIL_WEIGHT_CF, FV=$ENTAIL_WEIGHT_FV, CV=$ENTAIL_WEIGHT_CV"
echo ""
echo "  Wandb: project=$WANDB_PROJECT, mode=$WANDB_MODE"
if [ -n "$WANDB_ENTITY" ]; then
    echo "         entity=$WANDB_ENTITY"
fi
echo ""

# Ask for confirmation for full runs
if [ "$MODE" = "full" ]; then
    read -p "This will launch a FULL experiment (~1-2 days). Continue? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        echo "Aborted."
        exit 0
    fi
    echo ""
fi

# ============================================================================
# SUBMIT JOBS
# ============================================================================

echo "============================================================================"
echo "SUBMITTING SLURM JOBS"
echo "============================================================================"
echo ""

# Build account flag
ACCOUNT_FLAG=""
if [ -n "$ACCOUNT" ]; then
    ACCOUNT_FLAG="--account=$ACCOUNT"
fi

# ============================================================================
# STAGE 1: Setup
# ============================================================================
echo "[1/4] Submitting Setup..."

SETUP_JOB=$(sbatch --parsable \
    --partition="$PARTITION" \
    $ACCOUNT_FLAG \
    --output="$SLURM_OUT_DIR/hyperbolic_setup_${EXPERIMENT_ID}_%j.txt" \
    --error="$SLURM_ERROR_DIR/hyperbolic_setup_${EXPERIMENT_ID}_%j.txt" \
    --export=ALL,PYTHON_ENV="$PYTHON_ENV",OUTPUT_BASE="$OUTPUT_BASE" \
    "$SCRIPT_DIR/00_setup.slurm")

echo "      Job ID: $SETUP_JOB"
echo ""

# ============================================================================
# STAGE 2: Zero-shot Baseline Evaluation (runs in parallel with training)
# ============================================================================
echo "[2/4] Submitting Zero-shot Baseline evaluation..."

ZERO_SHOT_OUTPUT_DIR="$EXPERIMENT_DIR/zero_shot_baseline"
mkdir -p "$ZERO_SHOT_OUTPUT_DIR"

ZEROSHOT_JOB=$(sbatch --parsable \
    --partition="$PARTITION" \
    $ACCOUNT_FLAG \
    --dependency=afterok:$SETUP_JOB \
    --output="$SLURM_OUT_DIR/hyperbolic_zero_shot_${EXPERIMENT_ID}_%j.txt" \
    --error="$SLURM_ERROR_DIR/hyperbolic_zero_shot_${EXPERIMENT_ID}_%j.txt" \
    --export=ALL,\
PYTHON_ENV="$PYTHON_ENV",\
MODEL_PATH="$MODEL_PATH",\
DATA_ROOT="$DATA_ROOT",\
ANNO_PATH="$ANNO_PATH",\
OUTPUT_DIR="$ZERO_SHOT_OUTPUT_DIR",\
MAX_EVAL_SAMPLES="$MAX_EVAL_SAMPLES",\
NUM_FRAMES="$NUM_FRAMES",\
WANDB_API_KEY="$WANDB_API_KEY",\
WANDB_PROJECT="$WANDB_PROJECT",\
WANDB_ENTITY="$WANDB_ENTITY",\
WANDB_NAME="zero_shot_${MODE}_${DATETIME}",\
WANDB_DIR="$WANDB_DIR",\
WANDB_MODE="$WANDB_MODE" \
    "$SCRIPT_DIR/01_zero_shot_baseline.slurm")

echo "      Job ID: $ZEROSHOT_JOB"
echo "      -> Runs in PARALLEL with Hyperbolic training"
echo ""

# ============================================================================
# STAGE 3: Hyperbolic Training (runs in parallel with zero-shot)
# ============================================================================
echo "[3/4] Submitting Hyperbolic training & evaluation..."

HYPERBOLIC_OUTPUT_DIR="$EXPERIMENT_DIR/hyperbolic"
mkdir -p "$HYPERBOLIC_OUTPUT_DIR"

HYPERBOLIC_JOB=$(sbatch --parsable \
    --partition="$PARTITION" \
    $ACCOUNT_FLAG \
    --dependency=afterok:$SETUP_JOB \
    --output="$SLURM_OUT_DIR/hyperbolic_train_${EXPERIMENT_ID}_%j.txt" \
    --error="$SLURM_ERROR_DIR/hyperbolic_train_${EXPERIMENT_ID}_%j.txt" \
    --export=ALL,\
PYTHON_ENV="$PYTHON_ENV",\
MODEL_PATH="$MODEL_PATH",\
DATA_ROOT="$DATA_ROOT",\
ANNO_PATH="$ANNO_PATH",\
EXPERIMENT_DIR="$EXPERIMENT_DIR",\
OUTPUT_DIR="$HYPERBOLIC_OUTPUT_DIR",\
NUM_EPOCHS="$HYPERBOLIC_EPOCHS_RUN",\
BATCH_SIZE="$HYPERBOLIC_BATCH_SIZE",\
LEARNING_RATE="$HYPERBOLIC_LR",\
NUM_FRAMES="$NUM_FRAMES",\
ENTAIL_WEIGHT_CF="$ENTAIL_WEIGHT_CF",\
ENTAIL_WEIGHT_FV="$ENTAIL_WEIGHT_FV",\
ENTAIL_WEIGHT_CV="$ENTAIL_WEIGHT_CV",\
MAX_TRAIN_SAMPLES="$MAX_TRAIN_SAMPLES",\
WANDB_API_KEY="$WANDB_API_KEY",\
WANDB_PROJECT="$WANDB_PROJECT",\
WANDB_ENTITY="$WANDB_ENTITY",\
WANDB_NAME="hyperbolic_${MODE}_${DATETIME}",\
WANDB_DIR="$WANDB_DIR",\
WANDB_MODE="$WANDB_MODE" \
    "$SCRIPT_DIR/02_hyperbolic_full_pipeline.slurm")

echo "      Job ID: $HYPERBOLIC_JOB"
echo "      -> Runs in PARALLEL with Zero-shot baseline"
echo ""


# ============================================================================
# SAVE SUBMISSION INFO
# ============================================================================

SUBMIT_INFO="$EXPERIMENT_DIR/submission_info.txt"
cat > "$SUBMIT_INFO" << EOF
Hyperbolic Video-Text Retrieval Experiments - Submission Info
================================================================================

Submission Time: $(date)
Mode: $MODE
Experiment ID: $EXPERIMENT_ID

Job IDs:
  Setup:           $SETUP_JOB
  Zero-shot:       $ZEROSHOT_JOB
  Hyperbolic:      $HYPERBOLIC_JOB

Configuration:
  Model: $MODEL_PATH
  Data root: $DATA_ROOT
  Annotations: $ANNO_PATH
  Output: $EXPERIMENT_DIR
  Python env: $PYTHON_ENV
  Partition: $PARTITION
  Account: $ACCOUNT

Hyperbolic Parameters:
  Epochs: $HYPERBOLIC_EPOCHS_RUN
  Batch size: $HYPERBOLIC_BATCH_SIZE
  Learning rate: $HYPERBOLIC_LR
  Num frames: $NUM_FRAMES
  Entailment weights: CF=$ENTAIL_WEIGHT_CF, FV=$ENTAIL_WEIGHT_FV, CV=$ENTAIL_WEIGHT_CV
  Max samples: ${MAX_TRAIN_SAMPLES:-all}

Wandb:
  Project: $WANDB_PROJECT
  Entity: $WANDB_ENTITY
  Mode: $WANDB_MODE
  Directory: $WANDB_DIR

SLURM Outputs:
  Output: $SLURM_OUT_DIR
  Error: $SLURM_ERROR_DIR

Monitoring Commands:
  squeue -u \$USER
  sacct -j $SETUP_JOB,$ZEROSHOT_JOB,$HYPERBOLIC_JOB

Cancel Commands:
  scancel $SETUP_JOB $ZEROSHOT_JOB $HYPERBOLIC_JOB 

View Logs:
  tail -f $SLURM_OUT_DIR/hyperbolic_setup_${EXPERIMENT_ID}_$SETUP_JOB.txt
  tail -f $SLURM_OUT_DIR/hyperbolic_zero_shot_${EXPERIMENT_ID}_$ZEROSHOT_JOB.txt
  tail -f $SLURM_OUT_DIR/hyperbolic_train_${EXPERIMENT_ID}_$HYPERBOLIC_JOB.txt

EOF

# ============================================================================
# SUMMARY
# ============================================================================

echo "============================================================================"
echo "SUBMISSION COMPLETE"
echo "============================================================================"
echo ""
echo "Job dependency structure:"
echo ""
echo "  Setup ($SETUP_JOB)"
echo "     |-> Zero-shot ($ZEROSHOT_JOB) [PARALLEL]"
echo "     |-> Hyperbolic ($HYPERBOLIC_JOB) [PARALLEL]"
echo ""

if [ "$MODE" = "sanity" ]; then
    echo "Expected completion: ~40 minutes"
elif [ "$MODE" = "full" ]; then
    echo "Expected completion: ~1-2 days"
fi

echo ""
echo "Experiment directory: $EXPERIMENT_DIR"
echo "Submission info saved: $SUBMIT_INFO"
echo ""

# ============================================================================
# MONITORING COMMANDS
# ============================================================================

echo "Monitoring Commands:"
echo "--------------------"
echo ""
echo "Check job queue:"
echo "  squeue -u \$USER"
echo "  watch -n 5 squeue -u \$USER"
echo ""
echo "Check job status:"
echo "  sacct -j $SETUP_JOB,$ZEROSHOT_JOB,$HYPERBOLIC_JOB"
echo ""
echo "View live logs:"
echo "  tail -f $SLURM_OUT_DIR/hyperbolic_zero_shot_${EXPERIMENT_ID}_$ZEROSHOT_JOB.txt"
echo "  tail -f $SLURM_OUT_DIR/hyperbolic_train_${EXPERIMENT_ID}_$HYPERBOLIC_JOB.txt"
echo ""
echo "Cancel all jobs:"
echo "  scancel $SETUP_JOB $ZEROSHOT_JOB $HYPERBOLIC_JOB"
echo ""

if [ "$WANDB_MODE" != "disabled" ]; then
    echo "View results in wandb:"
    if [ -n "$WANDB_ENTITY" ]; then
        echo "  https://wandb.ai/$WANDB_ENTITY/$WANDB_PROJECT"
    else
        echo "  https://wandb.ai/YOUR_USERNAME/$WANDB_PROJECT"
    fi
    echo ""
fi

echo "============================================================================"
echo "Jobs submitted successfully!"
echo "============================================================================"
