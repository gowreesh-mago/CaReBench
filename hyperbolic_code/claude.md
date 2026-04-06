# Hyperbolic Video-Text Retrieval - Context Summary

## Overview

This package implements hyperbolic video-text retrieval using MERU's Lorentz model with hierarchical entailment structure:

```
Coarse-grained captions -> Fine-grained captions -> Video
(Most general)          (More specific)         (Most specific)
```

## Codebase Structure

```
hyperbolic_code/
├── models/
│   ├── lorentz_ops.py          # Hyperbolic operations (imports from MERU)
│   ├── projection_heads.py     # MLP projection layers
│   └── hyperbolic_encoder.py   # Main HyperbolicVideoTextModel
├── losses/
│   ├── contrastive_loss.py     # Hyperbolic contrastive loss with distance modes
│   ├── entailment_loss.py      # 3-level hierarchical entailment
│   └── combined_loss.py        # Combined loss function
├── data/
│   ├── hierarchical_dataset.py # Dataset with coarse/fine captions
│   └── collate.py              # Collate functions
├── training/
│   ├── trainer.py              # Training loop with WandB
│   └── checkpointing.py        # Checkpoint management (trainable params only)
├── evaluation/
│   └── retrieval_eval.py       # Hyperbolic retrieval metrics
├── utils/
│   ├── metrics.py              # Embedding norms, entailment stats
│   └── logging.py              # WandB utilities with config file support
├── configs/
│   ├── default.yaml            # Production config
│   ├── debug.yaml              # Testing config
│   └── wandb.yaml              # WandB configuration template
├── tests/
│   ├── test_lorentz_ops.py     # Lorentz operations tests
│   ├── test_gradient_flow.py   # Gradient flow tests
│   ├── test_trainable_layers.py # Trainable parameter tests
│   ├── test_backward_pass.py   # Backward pass tests
│   └── test_checkpointing.py   # Checkpoint save/load tests
├── scripts/                    # Bash scripts
├── train.py                    # Training entry point
└── evaluate.py                 # Evaluation entry point
```

## Key Components

### Model Architecture

**HyperbolicVideoTextModel** (`models/hyperbolic_encoder.py`)
- Wraps frozen Qwen2-VL encoder (EncoderForCaRe)
- Three separate MLP projection heads: video, coarse_text, fine_text
- Each MLP: Linear(3584->2048) -> LayerNorm -> GELU -> Dropout -> Linear(2048->512)
- Learnable parameters: `curv`, `video_alpha`, `coarse_text_alpha`, `fine_text_alpha`, `logit_scale`

**Encoding Flow:**
```
Euclidean Features (from frozen encoder, shape: B x 3584)
    -> MLP Projection (trainable, B x 512)
    -> Scale by alpha (learnable scalar)
    -> exp_map0 (lift to hyperboloid)
    -> Hyperbolic Features (B x 512)
```

### Hyperbolic Operations (`models/lorentz_ops.py`)

**Important:** This module now imports directly from MERU's implementation (`meru/meru/lorentz.py`) rather than duplicating code. This ensures consistency with the original MERU paper implementation.

Functions available:
- `exp_map0(x, curv)`: Euclidean -> Hyperboloid (tangent space to manifold)
- `log_map0(x, curv)`: Hyperboloid -> Euclidean (inverse)
- `pairwise_inner(x, y, curv)`: Lorentzian inner product (similarity)
- `pairwise_dist(x, y, curv)`: Geodesic distance
- `half_aperture(x, curv)`: Entailment cone aperture angle
- `oxy_angle(x, y, curv)`: Exterior angle in hyperbolic triangle

### Hierarchical Entailment (`losses/entailment_loss.py`)

Enforces hierarchy via cone entailment:
- More general concepts have wider cones (larger aperture)
- Specific concepts should lie within parent's cone

**Loss computation:**
```python
angle = oxy_angle(parent_feats, child_feats, curv)
aperture = half_aperture(parent_feats, curv)
loss = clamp(angle - aperture, min=0).mean()  # ReLU violation
```

### Contrastive Loss with Distance Modes (`losses/contrastive_loss.py`)

The contrastive loss supports three distance computation modes:

| Mode | Description | Use Case |
|------|-------------|----------|
| `inter` | Cross-modal distances (video-text) | Training (default) |
| `intra` | Within-modal distances (video-video, text-text) | Analysis only |
| `both` | Both inter and intra modal | Comprehensive logging |

**Logged metrics by mode:**
- **inter/both**: `inter_modal_dist_mean`, `inter_modal_dist_pos_mean`, `inter_modal_dist_neg_mean`
- **intra/both**: `intra_video_dist_mean`, `intra_text_dist_mean`, `intra_video_dist_std`, `intra_text_dist_std`

### Training Flow

1. Load frozen encoder (EncoderForCaRe from CaReBench)
2. Wrap with HyperbolicVideoTextModel
3. Train only: projection MLPs + scalar parameters
4. Loss = contrastive + weighted entailment terms
5. Clamp parameters after each step (curvature, alphas, logit_scale)

## Critical Files Reference

| File | Purpose | Key Functions |
|------|---------|---------------|
| `models/hyperbolic_encoder.py` | Main model | `encode_video()`, `encode_coarse_text()`, `encode_fine_text()` |
| `models/lorentz_ops.py` | Hyperbolic math (from MERU) | `exp_map0()`, `pairwise_inner()`, `oxy_angle()` |
| `losses/combined_loss.py` | Total loss | `forward()` returns dict with all loss components |
| `losses/contrastive_loss.py` | Contrastive loss | `DistanceMode`, `HyperbolicContrastiveLoss` |
| `training/trainer.py` | Training loop | `train()`, `_train_step()`, `_log_step()` |
| `training/checkpointing.py` | Checkpoints | `save()`, `load()` - saves only trainable params |
| `utils/logging.py` | WandB utilities | `init_wandb()`, `load_wandb_config()` |

## Learnable Parameters

| Parameter | Storage | Actual Value | Clamping |
|-----------|---------|--------------|----------|
| `curv` | log-space | `curv.exp()` | [curv_init/10, curv_init*10] |
| `video_alpha` | log-space | `alpha.exp()` | <= 1.0 (log <= 0) |
| `logit_scale` | log-space | `scale.exp()` | <= 100 (log <= 4.6052) |

## Default Hyperparameters

From MERU config:
- `curv_init`: 1.0
- `embed_dim`: 512
- `entail_weight`: 0.2
- `learning_rate`: 5e-5
- `weight_decay`: 0.2 (0 for bias/norm/scalars)
- `warmup_ratio`: 0.1

## Checkpointing System

The checkpoint system saves **only trainable parameters** to minimize storage:

**What is saved:**
- Projection head weights (video_proj, coarse_text_proj, fine_text_proj)
- Learnable scalars (curv, logit_scale, video_alpha, coarse_text_alpha, fine_text_alpha)
- Optimizer state
- Scheduler state
- Training metadata (epoch, global_step, metric)

**What is NOT saved:**
- Frozen encoder weights (Qwen2-VL)
- These are loaded fresh from the pretrained model path

**Checkpoint files:**
- `checkpoint_latest.pth` - Always updated
- `checkpoint_best.pth` - Updated when metric improves
- `checkpoint_{step:08d}.pth` - Periodic saves (configurable retention)

## WandB Configuration

WandB settings can be configured via `configs/wandb.yaml`:

```yaml
# API Authentication
api_key: ""  # Or use WANDB_API_KEY env var
entity: ""   # Username or team

# Project settings
project: hyperbolic-retrieval
run_name: null  # Auto-generated if null
tags: [hyperbolic, video-text, retrieval]

# Logging
save_code: true
log_freq: 10
offline: false
```

**Usage:**
```bash
python train.py --wandb_config configs/wandb.yaml ...
```

## Usage

**Training:**
```bash
MAX_SAMPLES=100 bash hyperbolic_code/scripts/train.sh
```

**Training with distance mode:**
```bash
python hyperbolic_code/train.py \
    --model_path /path/to/qwen2-vl \
    --anno_path /path/to/annotations.json \
    --data_root /path/to/videos \
    --output_dir ./outputs \
    --distance_mode both  # Options: inter, intra, both
```

**Evaluation:**
```bash
bash hyperbolic_code/scripts/evaluate.sh
```

**Testing:**
```bash
bash hyperbolic_code/scripts/run_tests.sh
# Or run specific tests:
python hyperbolic_code/tests/test_checkpointing.py
```

## Command Line Arguments

### train.py

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_path` | required | Path to Qwen2-VL model |
| `--anno_path` | required | Path to annotation JSON |
| `--data_root` | required | Root directory for videos |
| `--output_dir` | required | Output directory |
| `--config` | None | YAML config file |
| `--distance_mode` | `inter` | Distance mode: inter, intra, both |
| `--wandb_config` | None | WandB config file path |
| `--num_epochs` | 10 | Number of training epochs |
| `--batch_size` | 8 | Batch size |
| `--learning_rate` | 5e-5 | Learning rate |
| `--contrastive_weight` | 1.0 | Contrastive loss weight |
| `--entail_weight_cf` | 0.2 | Coarse->Fine entailment weight |
| `--entail_weight_fv` | 0.2 | Fine->Video entailment weight |
| `--entail_weight_cv` | 0.1 | Coarse->Video entailment weight |

## Recent Fixes / Modifications

- Initial implementation completed
- All unit tests passing (lorentz_ops, gradient_flow, trainable_layers, backward_pass, checkpointing)
- Added WandB config file support (`configs/wandb.yaml`) for API keys and experiment configurations
- Added `--wandb_config` argument to train.py for loading WandB settings
- Added inter/intra modal distance modes to contrastive loss (`--distance_mode inter|intra|both`)
- Refactored `lorentz_ops.py` to import from MERU's original `meru/meru/lorentz.py`
- Added comprehensive checkpoint tests (`tests/test_checkpointing.py`) verifying:
  - Checkpoints only save trainable parameters (not frozen encoder)
  - Loading restores trainable params correctly
  - Frozen encoder remains unchanged after loading
- Removed all resolved TODO comments from codebase

## Architecture Decisions

### Why Import from MERU Instead of Duplicating Code?
- Ensures mathematical correctness matches the original paper
- Single source of truth for hyperbolic operations
- Easier to track updates from MERU repository
- Reduces maintenance burden

### Why Save Only Trainable Parameters?
- Encoder (Qwen2-VL) is ~7B parameters, checkpoint would be huge
- Encoder is frozen and loaded from pretrained path anyway
- Trainable parameters (~25M) are what actually change during training
- Faster checkpoint save/load operations

### Why Three Distance Modes?
- `inter` (default): Standard cross-modal contrastive learning for training
- `intra`: Useful for analyzing embedding space clustering
- `both`: Comprehensive logging for debugging and analysis
