"""
Combined loss function for hyperbolic video-text retrieval.

Combines contrastive loss with hierarchical entailment loss.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .contrastive_loss import HyperbolicContrastiveLoss
from .entailment_loss import HierarchicalEntailmentLoss


class HyperbolicVideoTextLoss(nn.Module):
    """
    Combined loss function for hyperbolic video-text retrieval.

    Total loss = contrastive_weight * contrastive_loss
               + entail_weight_cf * entailment_coarse_fine
               + entail_weight_fv * entailment_fine_video
               + entail_weight_cv * entailment_coarse_video

    Args:
        contrastive_weight: Weight for contrastive loss (default 1.0)
        entail_weight_coarse_fine: Weight for coarse->fine entailment (default 0.2)
        entail_weight_fine_video: Weight for fine->video entailment (default 0.2)
        entail_weight_coarse_video: Weight for coarse->video entailment (default 0.1)
        min_radius: Minimum radius for entailment cone aperture computation
        distance_mode: Distance computation mode for contrastive loss.
            - "inter": Cross-modal distances only (default, for training)
            - "intra": Within-modal distances only (for analysis)
            - "both": Both inter and intra modal distances (for comprehensive logging)
    """

    def __init__(
        self,
        contrastive_weight: float = 1.0,
        entail_weight_coarse_fine: float = 0.2,
        entail_weight_fine_video: float = 0.2,
        entail_weight_coarse_video: float = 0.1,
        min_radius: float = 0.1,
        distance_mode: str = "inter",
    ):
        super().__init__()

        self.contrastive = HyperbolicContrastiveLoss(distance_mode=distance_mode)
        self.entailment = HierarchicalEntailmentLoss(min_radius=min_radius)
        self.distance_mode = distance_mode

        self.contrastive_weight = contrastive_weight
        self.entail_weight_cf = entail_weight_coarse_fine
        self.entail_weight_fv = entail_weight_fine_video
        self.entail_weight_cv = entail_weight_coarse_video

    def forward(
        self,
        video_feats: torch.Tensor,
        coarse_feats: torch.Tensor,
        fine_feats: torch.Tensor,
        curv: torch.Tensor,
        logit_scale: torch.Tensor,
        has_coarse: Optional[torch.Tensor] = None,
        has_fine: Optional[torch.Tensor] = None,
        contrastive_targets: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Compute combined loss.

        The contrastive loss is computed between video and fine-grained text
        (the primary retrieval task).

        Args:
            video_feats: Video features on hyperboloid, shape (B, D)
            coarse_feats: Coarse text features on hyperboloid, shape (B, D)
            fine_feats: Fine text features on hyperboloid, shape (B, D)
            curv: Curvature parameter
            logit_scale: Temperature scaling parameter
            has_coarse: Boolean mask for samples with coarse captions
            has_fine: Boolean mask for samples with fine captions
            contrastive_targets: Optional targets for contrastive loss

        Returns:
            Dictionary containing all loss components and the total loss
        """
        output = {}

        # ============================================================
        # Contrastive loss: video <-> fine_text (primary retrieval)
        # ============================================================
        contrast_results = self.contrastive(
            video_feats=video_feats,
            text_feats=fine_feats,
            curv=curv,
            logit_scale=logit_scale,
            targets=contrastive_targets,
        )
        output["contrastive_loss"] = contrast_results["contrastive_loss"]
        output["logit_scale"] = contrast_results["logit_scale"]

        # Include distance metrics based on mode
        for key in [
            "inter_modal_dist_mean", "inter_modal_dist_pos_mean", "inter_modal_dist_neg_mean",
            "intra_video_dist_mean", "intra_text_dist_mean",
            "intra_video_dist_std", "intra_text_dist_std",
        ]:
            if key in contrast_results:
                output[key] = contrast_results[key]

        # ============================================================
        # Hierarchical entailment losses
        # ============================================================
        entail_results = self.entailment(
            coarse_feats=coarse_feats,
            fine_feats=fine_feats,
            video_feats=video_feats,
            curv=curv,
            has_coarse=has_coarse,
            has_fine=has_fine,
        )
        output.update(entail_results)

        # ============================================================
        # Total loss
        # ============================================================
        total_loss = self.contrastive_weight * contrast_results["contrastive_loss"]

        if self.entail_weight_cf > 0:
            total_loss = total_loss + self.entail_weight_cf * entail_results["entailment_coarse_fine"]
        if self.entail_weight_fv > 0:
            total_loss = total_loss + self.entail_weight_fv * entail_results["entailment_fine_video"]
        if self.entail_weight_cv > 0:
            total_loss = total_loss + self.entail_weight_cv * entail_results["entailment_coarse_video"]

        output["loss"] = total_loss

        return output

    def extra_repr(self) -> str:
        return (
            f"contrastive_weight={self.contrastive_weight}, "
            f"entail_weight_cf={self.entail_weight_cf}, "
            f"entail_weight_fv={self.entail_weight_fv}, "
            f"entail_weight_cv={self.entail_weight_cv}, "
            f"distance_mode={self.distance_mode}"
        )
