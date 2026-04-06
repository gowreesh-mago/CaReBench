#!/bin/bash

# General job information and output files
#SBATCH --job-name=hyperbolic_setup
#SBATCH --output=/home/%u/hyperbolic_retrieval/outputs/slurm_out/hyperbolic_setup_%j.txt
#SBATCH --error=/home/%u/hyperbolic_retrieval/outputs/slurm_error/hyperbolic_setup_%j.txt
#SBATCH --partition=gpu
#SBATCH --account=

# Job resource information
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=1:00:00
#SBATCH --mem=8G
#SBATCH --nodes=1

# GPU resource information
#SBATCH --gpus=1
#SBATCH --ntasks-per-gpu=1

# ==============================================================================
# Setup environment and verify dependencies
# ==============================================================================

echo "=========================================="
echo "HYPERBOLIC VIDEO-TEXT RETRIEVAL SETUP"
echo "=========================================="
echo "Starting at: $(date)"
echo ""

# Activate environment
if [ -n "$PYTHON_ENV" ] && [ -f "$PYTHON_ENV" ]; then
    source "$PYTHON_ENV"
else
    echo "Warning: PYTHON_ENV not set or not found"
fi

# Set PYTHONPATH
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
export PYTHONPATH="${SCRIPT_DIR}/../../..:/path/to/carebench:${PYTHONPATH:-}"

# Create output directories
mkdir -p "${OUTPUT_BASE:-/home/$USER/hyperbolic_retrieval/outputs}"
mkdir -p "${SLURM_OUT_DIR:-/home/$USER/hyperbolic_retrieval/outputs/slurm_out}"
mkdir -p "${SLURM_ERROR_DIR:-/home/$USER/hyperbolic_retrieval/outputs/slurm_error}"
mkdir -p "${WANDB_DIR:-/home/$USER/hyperbolic_retrieval/outputs/wandb}"

echo "Checking dependencies..."

# Test Python imports
python -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA device: {torch.cuda.get_device_name(0)}')

# Test hyperbolic imports
try:
    from hyperbolic_code.models.hyperbolic_encoder import HyperbolicVideoTextModel
    from hyperbolic_code.models.lorentz_ops import exp_map0, pairwise_inner
    from hyperbolic_code.losses.combined_loss import HyperbolicVideoTextLoss
    print('Hyperbolic modules imported successfully')
except ImportError as e:
    print(f'Warning: Could not import hyperbolic modules: {e}')

# Test encoder imports
try:
    from models.modeling_encoders import AutoEncoder
    print('CaReBench encoder imported successfully')
except ImportError as e:
    print(f'Warning: Could not import CaReBench encoder: {e}')
"

echo ""
echo "Setup completed at: $(date)"
echo "=========================================="
