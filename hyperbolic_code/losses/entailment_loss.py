"""
Hierarchical entailment loss for hyperbolic video-text retrieval.

Implements 3-level entailment:
    Coarse-grained captions -> Fine-grained captions -> Video
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..models.lorentz_ops import oxy_angle, half_aperture


class HierarchicalEntailmentLoss(nn.Module):
    """
    Three-level hierarchical entailment loss.

    Enforces the entailment hierarchy in hyperbolic space:
        - Coarse text entails Fine text: oxy_angle(coarse, fine) <= half_aperture(coarse)
        - Fine text entails Video: oxy_angle(fine, video) <= half_aperture(fine)
        - Coarse text entails Video (transitive): oxy_angle(coarse, video) <= half_aperture(coarse)

    The loss penalizes when the angle between embeddings exceeds the
    half-aperture of the entailment cone.

    Loss = max(0, angle - aperture)  (ReLU clipping)
    """

    def __init__(self, min_radius: float = 0.1):
        """
        Args:
            min_radius: Minimum radius for half_aperture computation
                       (prevents undefined apertures near origin)
        """
        super().__init__()
        self.min_radius = min_radius

    def forward(
        self,
        coarse_feats: torch.Tensor,
        fine_feats: torch.Tensor,
        video_feats: torch.Tensor,
        curv: torch.Tensor,
        has_coarse: Optional[torch.Tensor] = None,
        has_fine: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Compute entailment losses for the hierarchy.

        Args:
            coarse_feats: Coarse text features on hyperboloid, shape (B, D)
            fine_feats: Fine text features on hyperboloid, shape (B, D)
            video_feats: Video features on hyperboloid, shape (B, D)
            curv: Curvature parameter (positive scalar)
            has_coarse: Boolean mask for samples with coarse captions, shape (B,)
            has_fine: Boolean mask for samples with fine captions, shape (B,)

        Returns:
            Dictionary containing:
                - entailment_coarse_fine: Loss for coarse -> fine entailment
                - entailment_fine_video: Loss for fine -> video entailment
                - entailment_coarse_video: Loss for coarse -> video entailment (transitive)
                - coarse_fine_violations: Number of coarse->fine violations
                - fine_video_violations: Number of fine->video violations
                - coarse_video_violations: Number of coarse->video violations
                - coarse_fine_angle_mean: Mean angle for coarse->fine
                - fine_video_angle_mean: Mean angle for fine->video
                - coarse_aperture_mean: Mean aperture for coarse
                - fine_aperture_mean: Mean aperture for fine
        """
        B = video_feats.shape[0]
        device = video_feats.device

        # Default masks: assume all samples have both caption types
        if has_coarse is None:
            has_coarse = torch.ones(B, dtype=torch.bool, device=device)
        if has_fine is None:
            has_fine = torch.ones(B, dtype=torch.bool, device=device)

        losses = {}

        # ============================================================
        # Entailment: Coarse -> Fine (coarse entails fine)
        # ============================================================
        mask_cf = has_coarse & has_fine
        if mask_cf.any():
            coarse_masked = coarse_feats[mask_cf]
            fine_masked = fine_feats[mask_cf]

            angle_cf = oxy_angle(coarse_masked, fine_masked, curv)
            aperture_c = half_aperture(coarse_masked, curv, min_radius=self.min_radius)
            violations_cf = torch.clamp(angle_cf - aperture_c, min=0)

            losses["entailment_coarse_fine"] = violations_cf.mean()
            losses["coarse_fine_violations"] = (violations_cf > 0).float().sum()
            losses["coarse_fine_angle_mean"] = angle_cf.mean()
            losses["coarse_aperture_mean"] = aperture_c.mean()
        else:
            losses["entailment_coarse_fine"] = torch.tensor(0.0, device=device)
            losses["coarse_fine_violations"] = torch.tensor(0.0, device=device)
            losses["coarse_fine_angle_mean"] = torch.tensor(0.0, device=device)
            losses["coarse_aperture_mean"] = torch.tensor(0.0, device=device)

        # ============================================================
        # Entailment: Fine -> Video (fine entails video)
        # ============================================================
        if has_fine.any():
            fine_masked = fine_feats[has_fine]
            video_masked = video_feats[has_fine]

            angle_fv = oxy_angle(fine_masked, video_masked, curv)
            aperture_f = half_aperture(fine_masked, curv, min_radius=self.min_radius)
            violations_fv = torch.clamp(angle_fv - aperture_f, min=0)

            losses["entailment_fine_video"] = violations_fv.mean()
            losses["fine_video_violations"] = (violations_fv > 0).float().sum()
            losses["fine_video_angle_mean"] = angle_fv.mean()
            losses["fine_aperture_mean"] = aperture_f.mean()
        else:
            losses["entailment_fine_video"] = torch.tensor(0.0, device=device)
            losses["fine_video_violations"] = torch.tensor(0.0, device=device)
            losses["fine_video_angle_mean"] = torch.tensor(0.0, device=device)
            losses["fine_aperture_mean"] = torch.tensor(0.0, device=device)

        # ============================================================
        # Entailment: Coarse -> Video (transitive, coarse entails video)
        # ============================================================
        if has_coarse.any():
            coarse_masked = coarse_feats[has_coarse]
            video_masked = video_feats[has_coarse]

            angle_cv = oxy_angle(coarse_masked, video_masked, curv)
            aperture_c = half_aperture(coarse_masked, curv, min_radius=self.min_radius)
            violations_cv = torch.clamp(angle_cv - aperture_c, min=0)

            losses["entailment_coarse_video"] = violations_cv.mean()
            losses["coarse_video_violations"] = (violations_cv > 0).float().sum()
            losses["coarse_video_angle_mean"] = angle_cv.mean()
        else:
            losses["entailment_coarse_video"] = torch.tensor(0.0, device=device)
            losses["coarse_video_violations"] = torch.tensor(0.0, device=device)
            losses["coarse_video_angle_mean"] = torch.tensor(0.0, device=device)

        return losses


class EntailmentLoss(nn.Module):
    """
    Simple two-way entailment loss (text entails image/video).

    This is the original MERU-style entailment loss where text should
    entail the corresponding image/video.
    """

    def __init__(self, min_radius: float = 0.1):
        super().__init__()
        self.min_radius = min_radius

    def forward(
        self,
        text_feats: torch.Tensor,
        video_feats: torch.Tensor,
        curv: torch.Tensor,
    ) -> dict:
        """
        Compute entailment loss: text should entail video.

        Args:
            text_feats: Text features on hyperboloid, shape (B, D)
            video_feats: Video features on hyperboloid, shape (B, D)
            curv: Curvature parameter

        Returns:
            Dictionary with entailment_loss and violations count
        """
        angle = oxy_angle(text_feats, video_feats, curv)
        aperture = half_aperture(text_feats, curv, min_radius=self.min_radius)
        violations = torch.clamp(angle - aperture, min=0)

        return {
            "entailment_loss": violations.mean(),
            "violations": (violations > 0).float().sum(),
            "angle_mean": angle.mean(),
            "aperture_mean": aperture.mean(),
        }
