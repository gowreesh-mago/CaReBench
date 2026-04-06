# Detailed Learnings: Hyperbolic Video-Text Retrieval

This document captures detailed technical learnings from implementing hyperbolic video-text retrieval with hierarchical entailment.

## 1. Hyperbolic Geometry Fundamentals

### The Lorentz Model

The Lorentz model represents hyperbolic space on a hyperboloid surface in Minkowski spacetime. A point x on the hyperboloid satisfies:

```
x_time² - ||x_space||² = 1/curv
```

where `x_time` is the time component and `x_space` are the space components.

**Key insight**: We only store/operate on `x_space` (D dimensions), computing `x_time` on-the-fly:
```python
x_time = sqrt(1/curv + ||x_space||²)
```

### Exponential Map (exp_map0)

Maps from Euclidean tangent space at the origin to the hyperboloid surface.

```python
def exp_map0(x, curv):
    rc_xnorm = sqrt(curv) * ||x||
    return sinh(rc_xnorm) * x / rc_xnorm
```

**Numerical stability**:
- Clamp `rc_xnorm` to `[eps, asinh(2^15)]` to prevent overflow in sinh
- For very small inputs, sinh(x) ≈ x, so division is safe

### Lorentzian Inner Product

Unlike Euclidean inner product, uses negative time component:

```python
def pairwise_inner(x, y, curv):
    xyl = x @ y.T - x_time @ y_time.T  # Note the minus!
    return xyl
```

**Key property**: Points closer together have **more negative** inner product (counterintuitive!). For similarity, we use this directly as "higher is better".

### Geodesic Distance

The shortest path on the hyperboloid:

```python
def pairwise_dist(x, y, curv):
    c_xyl = -curv * pairwise_inner(x, y, curv)
    return acosh(clamp(c_xyl, min=1+eps)) / sqrt(curv)
```

**Numerical stability**: Clamp acosh input to `>= 1+eps` since acosh is only defined for inputs >= 1.

## 2. Entailment Cones

### Concept

In hyperbolic space, we can define "entailment cones" - regions where more specific concepts should lie. A general concept (e.g., "animal") has a wide cone, while a specific concept (e.g., "golden retriever") has a narrow cone.

### Half Aperture

The half-angle of the entailment cone:

```python
def half_aperture(x, curv, min_radius=0.1):
    return arcsin(2 * min_radius / (||x|| * sqrt(curv)))
```

**Key insight**: Points farther from the origin (larger norm) have smaller apertures (narrower cones), representing more specific concepts.

### OXY Angle

The exterior angle at x in the triangle formed by Origin-X-Y:

```python
def oxy_angle(x, y, curv):
    # Derived from hyperbolic law of cosines
    ...
```

**Entailment check**: If `oxy_angle(x, y) <= half_aperture(x)`, then y lies within x's cone (x "entails" y).

## 3. Hierarchical Entailment Loss

### Three-Level Hierarchy

```
Coarse text (most general)
    -> Fine text (more specific)
    -> Video (most specific)
```

### Loss Formulation

For each entailment relationship (parent -> child):

```python
angle = oxy_angle(parent, child, curv)
aperture = half_aperture(parent, curv)
violation = max(0, angle - aperture)  # ReLU
loss = violation.mean()
```

This only penalizes when the child is **outside** the parent's cone.

### Balancing Weights

From MERU experiments:
- Contrastive weight: 1.0 (primary signal)
- Entailment weight: 0.2 (regularization)

Too high entailment weight can collapse representations.

## 4. Training Dynamics

### Parameter Clamping

Critical for stability:

```python
# Curvature: prevent extreme values
curv.data = clamp(curv.data, log(0.1), log(10))

# Alpha: prevent upscaling (should only downscale)
alpha.data = clamp(alpha.data, max=0)  # exp(0) = 1

# Logit scale: prevent extreme temperature
logit_scale.data = clamp(logit_scale.data, max=4.6052)  # exp(4.6) ≈ 100
```

### Log-Space Parameters

Store curvature and alpha in log-space:
- Ensures positivity: `curv = exp(curv_raw)` is always positive
- Better gradient dynamics for multiplicative parameters
- Easier clamping: just clamp the log value

### Freezing Strategy

- Freeze ALL encoder parameters (Qwen2-VL backbone)
- Train only: projection MLPs + scalar parameters
- Keep encoder in eval mode even when model is in train mode

## 5. Numerical Stability

### FP32 for Hyperbolic Operations

Always use FP32 for:
- Exponential map
- Distance computation
- Entailment loss

```python
with torch.autocast(device.type, dtype=torch.float32):
    feats = exp_map0(feats, curv.exp())
```

### Epsilon Values

Standard epsilon: 1e-8 for:
- Division safety
- Acosh input clamping
- Arcsin input clamping

### Gradient Clipping

Consider gradient clipping for entailment loss, especially early in training when geometry is unstable.

## 6. Embedding Norms and Hierarchy

### Expected Behavior

After successful training:
- `||coarse_text||` < `||fine_text||` < `||video||`
- More specific concepts are farther from origin
- General concepts stay near origin (large apertures)

### Monitoring

Track these during training:
- Mean norms at each level
- Entailment violation rates
- Aperture distributions

## 7. Retrieval with Hyperbolic Distance

### Similarity Metric

Two options:
1. **Negative distance**: `-pairwise_dist(x, y, curv)` (higher = closer = more similar)
2. **Lorentzian inner product**: `pairwise_inner(x, y, curv)` (higher = more similar, but less intuitive)

MERU uses inner product for efficiency; both work for ranking.

### Recall@K Computation

Same as Euclidean retrieval, just with hyperbolic similarity scores:

```python
scores = -pairwise_dist(queries, gallery, curv)
topk = scores.argsort(descending=True)[:, :k]
recall = (correct_retrieved / total_queries) * 100
```

## 8. Common Pitfalls

### 1. Forgetting to Clamp Parameters
- Always clamp before forward pass
- Especially curvature - can explode or collapse

### 2. Wrong Gradient Flow
- Encoder must be completely frozen
- Check `requires_grad` after model creation

### 3. Batch Normalization in Encoder
- Even frozen BN layers have running stats
- Always set encoder to eval mode

### 4. Mixed Precision Issues
- Hyperbolic ops need FP32
- Use autocast context manager carefully

### 5. Entailment Loss Dominating
- Start with low weight (0.1-0.2)
- Monitor contrastive loss doesn't stagnate

## 9. Implementation Learnings (Recent)

### MERU Integration

**Decision**: Import lorentz operations from MERU's original implementation rather than duplicating code.

```python
# hyperbolic_code/models/lorentz_ops.py
from meru.lorentz import (
    pairwise_inner, pairwise_dist, exp_map0, log_map0,
    half_aperture, oxy_angle,
)
```

**Benefits**:
- Ensures mathematical correctness matches the MERU paper
- Single source of truth for hyperbolic operations
- Easier to track updates from MERU repository
- Reduces maintenance burden

**Implementation**: Dynamic path insertion to handle MERU as a submodule:
```python
_meru_path = Path(__file__).parent.parent.parent / "meru"
sys.path.insert(0, str(_meru_path))
```

### Distance Mode Analysis

**Learning**: Different distance modes are useful for different purposes:

| Mode | Use Case | Key Insight |
|------|----------|-------------|
| `inter` | Training | Standard cross-modal contrastive learning |
| `intra` | Analysis | Detect embedding collapse |
| `both` | Debugging | Full picture of embedding space |

**Monitoring Intra-Modal Distances**:
- If `intra_video_dist_mean` and `intra_text_dist_mean` become very small, embeddings are collapsing
- Healthy training shows moderate intra-modal distances with good separation
- Std values help detect whether embeddings are uniformly spread

### Checkpoint Size Optimization

**Key Numbers**:
- Full model (with Qwen2-VL): ~14GB
- Trainable parameters only: ~100MB
- Reduction: ~99.3%

**What to Save**:
```python
def _get_trainable_state_dict(model):
    return {
        name: param.data.clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
```

**Critical**: Always load encoder from pretrained path, not from checkpoint.

### WandB Configuration Management

**Learning**: Separate config file for WandB settings is cleaner than mixing with training config.

**Priority Order** (later overrides earlier):
1. Template defaults (`wandb.yaml`)
2. User config (`wandb_local.yaml` - gitignored)
3. Environment variables (`WANDB_API_KEY`)
4. Command line (`--wandb_project`)

**Best Practice**: Create `wandb_local.yaml` for personal API keys (never commit).

## 10. Testing Learnings

### What to Test for Hyperbolic Operations

1. **Gradient flow**: Verify gradients reach all trainable parameters
2. **Numerical stability**: Test with extreme curvature values
3. **Entailment geometry**: Verify cone relationships

### Checkpoint Testing Strategy

Key tests that caught bugs:
```python
# Verify encoder not in checkpoint
assert not any("encoder" in k for k in state_dict.keys())

# Verify values restored correctly
assert model.curv.item() == saved_value

# Verify encoder unchanged after load
assert torch.allclose(model.encoder.weight, original_weight)
```

### Test Independence from pytest

**Learning**: Tests should work without pytest for environments where it's not installed:
```python
try:
    import pytest
    PYTEST_AVAILABLE = True
except ImportError:
    PYTEST_AVAILABLE = False

if __name__ == "__main__":
    if PYTEST_AVAILABLE:
        pytest.main([__file__, "-v"])
    else:
        run_tests_without_pytest()
```

## 11. Future Directions

### Potential Improvements

1. **Learnable min_radius**: Currently fixed at 0.1
2. **Separate curvatures**: Different curv for text vs video
3. **Attention-based aggregation**: For video frames before projection
4. **Hard negative mining**: For contrastive loss
5. **Curriculum learning**: Start with easy entailment, increase difficulty
6. **Distributed training support**: Gather features across GPUs
7. **Mixed precision for hyperbolic ops**: Investigate stability with FP16

### Open Questions

1. Optimal entailment weight schedule?
2. Best way to handle missing coarse captions?
3. How to extend to multi-level hierarchies (>3)?
4. Cross-modal curvature adaptation?
5. Relationship between curvature and embedding dimension?
6. Optimal balance between inter and intra modal distance monitoring?
