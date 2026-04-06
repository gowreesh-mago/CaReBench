"""
Metrics computation for hyperbolic video-text retrieval.

Includes embedding norm tracking, entailment statistics, and verbose metrics.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import torch

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from models.lorentz_ops import oxy_angle, half_aperture


def compute_embedding_norms(
    video_feats: torch.Tensor,
    coarse_feats: torch.Tensor,
    fine_feats: torch.Tensor,
) -> Dict[str, float]:
    """
    Compute embedding norms at each level of the hierarchy.

    In hyperbolic space, the norm (distance from origin) indicates
    the specificity of the concept - larger norms = more specific.

    Args:
        video_feats: Video features on hyperboloid, shape (B, D)
        coarse_feats: Coarse text features on hyperboloid, shape (B, D)
        fine_feats: Fine text features on hyperboloid, shape (B, D)

    Returns:
        Dictionary with norm statistics for each modality
    """
    return {
        # Video norms (should be largest - most specific)
        "video_norm_mean": video_feats.norm(dim=-1).mean().item(),
        "video_norm_std": video_feats.norm(dim=-1).std().item(),
        "video_norm_min": video_feats.norm(dim=-1).min().item(),
        "video_norm_max": video_feats.norm(dim=-1).max().item(),
        # Coarse text norms (should be smallest - most general)
        "coarse_norm_mean": coarse_feats.norm(dim=-1).mean().item(),
        "coarse_norm_std": coarse_feats.norm(dim=-1).std().item(),
        "coarse_norm_min": coarse_feats.norm(dim=-1).min().item(),
        "coarse_norm_max": coarse_feats.norm(dim=-1).max().item(),
        # Fine text norms (should be in between)
        "fine_norm_mean": fine_feats.norm(dim=-1).mean().item(),
        "fine_norm_std": fine_feats.norm(dim=-1).std().item(),
        "fine_norm_min": fine_feats.norm(dim=-1).min().item(),
        "fine_norm_max": fine_feats.norm(dim=-1).max().item(),
    }


def compute_entailment_stats(
    coarse_feats: torch.Tensor,
    fine_feats: torch.Tensor,
    video_feats: torch.Tensor,
    curv: torch.Tensor,
    min_radius: float = 0.1,
) -> Dict[str, float]:
    """
    Compute detailed entailment statistics for each level of the hierarchy.

    Args:
        coarse_feats: Coarse text features on hyperboloid
        fine_feats: Fine text features on hyperboloid
        video_feats: Video features on hyperboloid
        curv: Curvature parameter
        min_radius: Minimum radius for aperture computation

    Returns:
        Dictionary with entailment statistics
    """
    stats = {}

    # Coarse -> Fine entailment
    angle_cf = oxy_angle(coarse_feats, fine_feats, curv)
    aperture_c = half_aperture(coarse_feats, curv, min_radius=min_radius)
    margin_cf = aperture_c - angle_cf  # positive = satisfied

    stats["coarse_fine_angle_mean"] = angle_cf.mean().item()
    stats["coarse_fine_angle_std"] = angle_cf.std().item()
    stats["coarse_fine_aperture_mean"] = aperture_c.mean().item()
    stats["coarse_fine_aperture_std"] = aperture_c.std().item()
    stats["coarse_fine_margin_mean"] = margin_cf.mean().item()
    stats["coarse_fine_margin_std"] = margin_cf.std().item()
    stats["coarse_fine_violation_rate"] = (margin_cf < 0).float().mean().item()
    stats["coarse_fine_satisfaction_rate"] = (margin_cf >= 0).float().mean().item()

    # Fine -> Video entailment
    angle_fv = oxy_angle(fine_feats, video_feats, curv)
    aperture_f = half_aperture(fine_feats, curv, min_radius=min_radius)
    margin_fv = aperture_f - angle_fv

    stats["fine_video_angle_mean"] = angle_fv.mean().item()
    stats["fine_video_angle_std"] = angle_fv.std().item()
    stats["fine_video_aperture_mean"] = aperture_f.mean().item()
    stats["fine_video_aperture_std"] = aperture_f.std().item()
    stats["fine_video_margin_mean"] = margin_fv.mean().item()
    stats["fine_video_margin_std"] = margin_fv.std().item()
    stats["fine_video_violation_rate"] = (margin_fv < 0).float().mean().item()
    stats["fine_video_satisfaction_rate"] = (margin_fv >= 0).float().mean().item()

    # Coarse -> Video entailment (transitive)
    angle_cv = oxy_angle(coarse_feats, video_feats, curv)
    margin_cv = aperture_c - angle_cv

    stats["coarse_video_angle_mean"] = angle_cv.mean().item()
    stats["coarse_video_angle_std"] = angle_cv.std().item()
    stats["coarse_video_margin_mean"] = margin_cv.mean().item()
    stats["coarse_video_margin_std"] = margin_cv.std().item()
    stats["coarse_video_violation_rate"] = (margin_cv < 0).float().mean().item()
    stats["coarse_video_satisfaction_rate"] = (margin_cv >= 0).float().mean().item()

    # Overall statistics
    total_pairs = coarse_feats.shape[0] * 3  # 3 entailment relationships
    total_violations = (
        (margin_cf < 0).float().sum() +
        (margin_fv < 0).float().sum() +
        (margin_cv < 0).float().sum()
    )
    stats["overall_violation_rate"] = (total_violations / total_pairs).item()

    return stats


def compute_per_sample_margins(
    coarse_feats: torch.Tensor,
    fine_feats: torch.Tensor,
    video_feats: torch.Tensor,
    curv: torch.Tensor,
    min_radius: float = 0.1,
) -> Dict[str, torch.Tensor]:
    """
    Compute per-sample entailment margins for detailed analysis.

    Args:
        coarse_feats: Coarse text features
        fine_feats: Fine text features
        video_feats: Video features
        curv: Curvature parameter
        min_radius: Minimum radius for aperture computation

    Returns:
        Dictionary with per-sample margin tensors
    """
    angle_cf = oxy_angle(coarse_feats, fine_feats, curv)
    aperture_c = half_aperture(coarse_feats, curv, min_radius=min_radius)
    margin_cf = aperture_c - angle_cf

    angle_fv = oxy_angle(fine_feats, video_feats, curv)
    aperture_f = half_aperture(fine_feats, curv, min_radius=min_radius)
    margin_fv = aperture_f - angle_fv

    angle_cv = oxy_angle(coarse_feats, video_feats, curv)
    margin_cv = aperture_c - angle_cv

    return {
        "margin_coarse_fine": margin_cf,
        "margin_fine_video": margin_fv,
        "margin_coarse_video": margin_cv,
        "angle_coarse_fine": angle_cf,
        "angle_fine_video": angle_fv,
        "angle_coarse_video": angle_cv,
        "aperture_coarse": aperture_c,
        "aperture_fine": aperture_f,
    }


def save_verbose_metrics(
    metrics: dict,
    output_dir: Path,
    prefix: str = "latest",
) -> Path:
    """
    Save verbose metrics as JSON file.

    These metrics are too detailed for WandB but useful for analysis.

    Args:
        metrics: Dictionary of metrics (can contain tensors)
        output_dir: Directory to save to
        prefix: Filename prefix ("latest" or "best")

    Returns:
        Path to saved file
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Convert tensors to lists for JSON serialization
    json_metrics = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            json_metrics[key] = value.tolist()
        else:
            json_metrics[key] = value

    filepath = output_dir / f"verbose_metrics_{prefix}.json"
    with open(filepath, "w") as f:
        json.dump(json_metrics, f, indent=2)

    return filepath


def load_verbose_metrics(output_dir: Path, prefix: str = "latest") -> dict:
    """
    Load verbose metrics from JSON file.

    Args:
        output_dir: Directory containing metrics file
        prefix: Filename prefix

    Returns:
        Dictionary of metrics
    """
    filepath = Path(output_dir) / f"verbose_metrics_{prefix}.json"
    with open(filepath) as f:
        return json.load(f)
