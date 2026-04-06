#!/bin/bash
# ==============================================================================
# Shared configuration for hyperbolic video-text retrieval experiments
# ==============================================================================
# Copy this file and set your values:
#   cp config.sh.example config.sh
#   vim config.sh
# ==============================================================================

# WandB API Key (required for online logging)
# Get your key from: https://wandb.ai/authorize
export WANDB_API_KEY="${WANDB_API_KEY:-}"

# HuggingFace Token (if needed for model downloads)
export HF_TOKEN="${HF_TOKEN:-}"

# ==============================================================================
# PATHS - EDIT THESE FOR YOUR SETUP
# ==============================================================================

# Model checkpoints
export MODEL_PATH="${MODEL_PATH:-/path/to/qwen2-vl-7b}"

# Data paths
export DATA_ROOT="${DATA_ROOT:-/path/to/video/root}"
export ANNO_PATH="${ANNO_PATH:-/path/to/annotations.json}"
export DATA_CONFIG="${DATA_CONFIG:-}"

# Output paths
export OUTPUT_BASE="${OUTPUT_BASE:-/home/$USER/hyperbolic_retrieval/outputs}"
export SLURM_OUT_DIR="${SLURM_OUT_DIR:-$OUTPUT_BASE/slurm_out}"
export SLURM_ERROR_DIR="${SLURM_ERROR_DIR:-$OUTPUT_BASE/slurm_error}"
export WANDB_DIR="${WANDB_DIR:-$OUTPUT_BASE/wandb}"

# ==============================================================================
# SLURM Configuration
# ==============================================================================

export PARTITION="${PARTITION:-gpu}"
export ACCOUNT="${ACCOUNT:-}"
export PYTHON_ENV="${PYTHON_ENV:-/path/to/your/conda/env/bin/activate}"

# ==============================================================================
# WandB Configuration
# ==============================================================================

export WANDB_PROJECT="${WANDB_PROJECT:-hyperbolic-video-retrieval}"
export WANDB_ENTITY="${WANDB_ENTITY:-}"
export WANDB_MODE="${WANDB_MODE:-online}"  # online, offline, or disabled

# ==============================================================================
# Training Hyperparameters (can be overridden)
# ==============================================================================

# Hyperbolic model training
export HYPERBOLIC_EPOCHS="${HYPERBOLIC_EPOCHS:-10}"
export HYPERBOLIC_BATCH_SIZE="${HYPERBOLIC_BATCH_SIZE:-8}"
export HYPERBOLIC_LR="${HYPERBOLIC_LR:-5e-5}"
export NUM_FRAMES="${NUM_FRAMES:-32}"

# Loss weights
export ENTAIL_WEIGHT_CF="${ENTAIL_WEIGHT_CF:-0.2}"
export ENTAIL_WEIGHT_FV="${ENTAIL_WEIGHT_FV:-0.2}"
export ENTAIL_WEIGHT_CV="${ENTAIL_WEIGHT_CV:-0.1}"
