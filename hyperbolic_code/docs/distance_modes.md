# Distance Computation Modes

This document explains the inter-modal and intra-modal distance computation modes in the hyperbolic contrastive loss.

## Overview

The contrastive loss supports three distance computation modes to provide flexibility for training and analysis:

| Mode | Description | Primary Use |
|------|-------------|-------------|
| `inter` | Cross-modal distances only | Training (default) |
| `intra` | Within-modal distances only | Embedding analysis |
| `both` | Both inter and intra | Comprehensive logging |

## Usage

### Command Line

```bash
python hyperbolic_code/train.py \
    --distance_mode both \
    --model_path /path/to/qwen2-vl \
    --output_dir ./outputs
```

### In Code

```python
from hyperbolic_code.losses.contrastive_loss import HyperbolicContrastiveLoss, DistanceMode

# Default (inter-modal only)
loss_fn = HyperbolicContrastiveLoss(distance_mode="inter")

# Intra-modal only (for analysis)
loss_fn = HyperbolicContrastiveLoss(distance_mode="intra")

# Both modes (comprehensive logging)
loss_fn = HyperbolicContrastiveLoss(distance_mode="both")
```

## Mode Details

### Inter-Modal Mode (`inter`)

Computes distances between different modalities (video and text).

**What is computed:**
- Video-to-text pairwise distances
- Text-to-video pairwise distances
- Contrastive loss using these distances

**Metrics logged:**
```python
{
    "contrastive_loss": float,           # The training loss
    "inter_modal_dist_mean": float,      # Mean of all v2t distances
    "inter_modal_dist_pos_mean": float,  # Mean of positive pair distances (diagonal)
    "inter_modal_dist_neg_mean": float,  # Mean of negative pair distances (off-diagonal)
}
```

**Use case:** Standard training mode. This is what you want for optimizing video-text retrieval.

### Intra-Modal Mode (`intra`)

Computes distances within the same modality.

**What is computed:**
- Video-to-video pairwise distances
- Text-to-text pairwise distances
- NO contrastive loss (returns 0.0)

**Metrics logged:**
```python
{
    "contrastive_loss": 0.0,             # No loss computed
    "intra_video_dist_mean": float,      # Mean video-video distance
    "intra_text_dist_mean": float,       # Mean text-text distance
    "intra_video_dist_std": float,       # Std of video-video distances
    "intra_text_dist_std": float,        # Std of text-text distances
}
```

**Use case:** Analysis of embedding space clustering. Useful for understanding:
- How spread out video embeddings are
- How spread out text embeddings are
- Whether embeddings cluster by semantic similarity

### Both Mode (`both`)

Computes both inter-modal and intra-modal distances.

**What is computed:**
- All inter-modal distances
- All intra-modal distances
- Contrastive loss using inter-modal distances

**Metrics logged:**
```python
{
    "contrastive_loss": float,
    # Inter-modal metrics
    "inter_modal_dist_mean": float,
    "inter_modal_dist_pos_mean": float,
    "inter_modal_dist_neg_mean": float,
    # Intra-modal metrics
    "intra_video_dist_mean": float,
    "intra_text_dist_mean": float,
    "intra_video_dist_std": float,
    "intra_text_dist_std": float,
}
```

**Use case:** Comprehensive monitoring during training. Helps diagnose:
- Whether cross-modal alignment is improving (inter distances)
- Whether embeddings are collapsing (intra distances becoming too small)
- The balance between modality separation and alignment

## Mathematical Background

### Hyperbolic Distance

In the Lorentz model of hyperbolic space, distances are computed using:

```python
def pairwise_dist(x, y, curv):
    # Lorentzian inner product
    x_time = sqrt(1/curv + ||x||^2)
    y_time = sqrt(1/curv + ||y||^2)
    inner = x @ y.T - x_time @ y_time.T

    # Geodesic distance
    dist = acosh(clamp(-curv * inner, min=1+eps)) / sqrt(curv)
    return dist
```

### Positive vs Negative Pairs

For a batch of size B with matched video-text pairs:

```
Distance Matrix D (B x B):
         text_0  text_1  text_2  ...
video_0  [pos]   neg     neg     ...
video_1   neg   [pos]    neg     ...
video_2   neg    neg    [pos]    ...
...
```

- **Positive pairs** (diagonal): Matched video-text pairs
- **Negative pairs** (off-diagonal): Unmatched pairs

The contrastive loss encourages:
- Positive pairs to have **small** distances
- Negative pairs to have **large** distances

### Intra-Modal Distance Interpretation

For within-modality distances:

**Small intra-modal distances suggest:**
- Embeddings are clustered (potentially collapsing)
- Similar content is mapped to similar embeddings
- May indicate mode collapse if too small

**Large intra-modal distances suggest:**
- Embeddings are well-spread in the space
- Good use of the hyperbolic space capacity
- Diverse representations

**Ideal behavior:**
- Intra-modal std should be moderate (not too small, not too large)
- Semantically similar items should be closer within modality

## Practical Recommendations

### For Training

Use `--distance_mode inter` (default):
- Most efficient (no extra distance computations)
- Standard contrastive learning objective
- Sufficient for most training scenarios

### For Debugging/Analysis

Use `--distance_mode both`:
- Monitor for embedding collapse (decreasing intra distances)
- Verify positive/negative distance separation
- Diagnose training issues

### For Pure Analysis

Use `--distance_mode intra` (with evaluation script):
- Analyze embedding space structure
- No gradient computation needed
- Useful for post-training analysis

## Example Analysis

### Healthy Training Metrics

```
Step 1000:
  inter_modal_dist_pos_mean: 2.5   # Positive pairs are close
  inter_modal_dist_neg_mean: 8.3   # Negative pairs are far
  intra_video_dist_mean: 5.2       # Videos well-spread
  intra_text_dist_mean: 4.8        # Texts well-spread
```

### Signs of Embedding Collapse

```
Step 1000:
  inter_modal_dist_pos_mean: 0.1   # Too close
  inter_modal_dist_neg_mean: 0.3   # Also too close!
  intra_video_dist_mean: 0.2       # Collapsed
  intra_text_dist_mean: 0.2        # Collapsed
```

**Fix:** Reduce learning rate, add regularization, or adjust curvature.

### Signs of Under-Optimization

```
Step 1000:
  inter_modal_dist_pos_mean: 7.5   # Not learning
  inter_modal_dist_neg_mean: 7.8   # No separation
  intra_video_dist_mean: 12.1      # Random
  intra_text_dist_mean: 11.9       # Random
```

**Fix:** Increase learning rate, check data loading, verify gradients flow.

## Integration with WandB

All distance metrics are automatically logged to WandB when enabled:

```python
# In trainer.py
wandb.log({
    "train/inter_modal_dist_mean": loss_dict["inter_modal_dist_mean"],
    "train/inter_modal_dist_pos_mean": loss_dict["inter_modal_dist_pos_mean"],
    "train/inter_modal_dist_neg_mean": loss_dict["inter_modal_dist_neg_mean"],
    "train/intra_video_dist_mean": loss_dict["intra_video_dist_mean"],
    "train/intra_text_dist_mean": loss_dict["intra_text_dist_mean"],
    # ...
})
```

Create a WandB panel to visualize these metrics over training to monitor embedding quality.
