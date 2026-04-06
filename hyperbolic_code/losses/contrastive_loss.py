"""
Hyperbolic contrastive loss using negative Lorentzian distance as similarity.

Supports three distance computation modes:
- inter: Cross-modal distances only (video-text) - default for training
- intra: Within-modal distances only (video-video, text-text) - for analysis
- both: Both inter and intra modal distances - for comprehensive logging
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.lorentz_ops import pairwise_dist


class DistanceMode(Enum):
    """Distance computation modes for contrastive loss."""
    INTER = "inter"   # Cross-modal only (video-text)
    INTRA = "intra"   # Within-modal only (video-video, text-text)
    BOTH = "both"     # Both inter and intra modal


class HyperbolicContrastiveLoss(nn.Module):
    """
    Contrastive loss using negative Lorentzian distance as similarity measure.

    In hyperbolic space, we use -distance as the similarity (higher is better match).
    This is similar to CLIP's cosine similarity but operates in hyperbolic space.

    The loss computes cross-entropy between the similarity scores and the
    diagonal targets (matching pairs).

    Args:
        distance_mode: Mode for distance computation (inter, intra, or both).
            - inter: Cross-modal distances (video-text) for contrastive loss
            - intra: Within-modal distances for analysis/logging
            - both: Compute both for comprehensive metrics
    """

    def __init__(self, distance_mode: str = "inter"):
        super().__init__()
        if isinstance(distance_mode, str):
            distance_mode = DistanceMode(distance_mode)
        self.distance_mode = distance_mode

    def forward(
        self,
        video_feats: torch.Tensor,
        text_feats: torch.Tensor,
        curv: torch.Tensor,
        logit_scale: torch.Tensor,
        targets: torch.Tensor = None,
    ) -> dict:
        """
        Compute symmetric contrastive loss.

        Args:
            video_feats: Video features on hyperboloid, shape (B, D)
            text_feats: Text features on hyperboloid, shape (B, D) or (B', D) for gathered
            curv: Curvature parameter (positive scalar)
            logit_scale: Temperature scaling parameter
            targets: Optional target indices. If None, uses diagonal (0, 1, 2, ...)

        Returns:
            Dictionary containing:
                - contrastive_loss: The computed loss value
                - video_logits: Similarity scores for video-to-text
                - text_logits: Similarity scores for text-to-video
                - logit_scale: The used logit scale value
                - inter_modal_dist_mean: Mean inter-modal distance (if mode is inter or both)
                - intra_video_dist_mean: Mean video-video distance (if mode is intra or both)
                - intra_text_dist_mean: Mean text-text distance (if mode is intra or both)
        """
        result = {}
        batch_size = video_feats.shape[0]

        # Default targets: diagonal should be positive
        if targets is None:
            targets = torch.arange(batch_size, device=video_feats.device)

        # Compute inter-modal distances (always needed for loss when mode is inter or both)
        if self.distance_mode in (DistanceMode.INTER, DistanceMode.BOTH):
            # Compute pairwise distances (lower is better match)
            # Use -distance as logits (higher is better)
            inter_dist_v2t = pairwise_dist(video_feats, text_feats, curv)
            inter_dist_t2v = pairwise_dist(text_feats, video_feats, curv)

            video_logits = -inter_dist_v2t * logit_scale
            text_logits = -inter_dist_t2v * logit_scale

            # Symmetric cross-entropy loss
            loss = 0.5 * (
                F.cross_entropy(video_logits, targets)
                + F.cross_entropy(text_logits, targets)
            )

            result["contrastive_loss"] = loss
            result["video_logits"] = video_logits.detach()
            result["text_logits"] = text_logits.detach()

            # Log inter-modal distance statistics
            # Positive pairs: diagonal elements
            pos_dist = inter_dist_v2t.diag()
            # Negative pairs: off-diagonal elements
            mask = ~torch.eye(batch_size, dtype=torch.bool, device=video_feats.device)
            neg_dist = inter_dist_v2t[mask]

            result["inter_modal_dist_mean"] = inter_dist_v2t.mean().detach()
            result["inter_modal_dist_pos_mean"] = pos_dist.mean().detach()
            result["inter_modal_dist_neg_mean"] = neg_dist.mean().detach()

        # Compute intra-modal distances (for analysis)
        if self.distance_mode in (DistanceMode.INTRA, DistanceMode.BOTH):
            # Video-video distances
            intra_video_dist = pairwise_dist(video_feats, video_feats, curv)
            # Text-text distances
            intra_text_dist = pairwise_dist(text_feats, text_feats, curv)

            # Exclude self-distances (diagonal)
            mask = ~torch.eye(batch_size, dtype=torch.bool, device=video_feats.device)
            intra_video_off_diag = intra_video_dist[mask]
            intra_text_off_diag = intra_text_dist[mask]

            result["intra_video_dist_mean"] = intra_video_off_diag.mean().detach()
            result["intra_text_dist_mean"] = intra_text_off_diag.mean().detach()
            result["intra_video_dist_std"] = intra_video_off_diag.std().detach()
            result["intra_text_dist_std"] = intra_text_off_diag.std().detach()

            # For intra-only mode, we don't compute a training loss
            # (typically used for analysis only)
            if self.distance_mode == DistanceMode.INTRA:
                result["contrastive_loss"] = torch.tensor(0.0, device=video_feats.device)
                result["video_logits"] = torch.zeros(batch_size, batch_size, device=video_feats.device)
                result["text_logits"] = torch.zeros(batch_size, batch_size, device=video_feats.device)

        result["logit_scale"] = logit_scale.detach() if torch.is_tensor(logit_scale) else logit_scale

        return result


class HyperbolicContrastiveLossWithGather(nn.Module):
    """
    Contrastive loss with support for distributed training (gathering features).

    This version gathers features from all GPUs to increase the number of
    negatives in the contrastive loss.
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        video_feats: torch.Tensor,
        text_feats: torch.Tensor,
        all_video_feats: torch.Tensor,
        all_text_feats: torch.Tensor,
        curv: torch.Tensor,
        logit_scale: torch.Tensor,
        rank: int = 0,
    ) -> dict:
        """
        Compute symmetric contrastive loss with gathered features.

        Args:
            video_feats: Local video features, shape (B, D)
            text_feats: Local text features, shape (B, D)
            all_video_feats: Gathered video features from all GPUs, shape (B*world_size, D)
            all_text_feats: Gathered text features from all GPUs, shape (B*world_size, D)
            curv: Curvature parameter
            logit_scale: Temperature scaling parameter
            rank: Rank of current GPU process

        Returns:
            Dictionary containing loss and auxiliary information
        """
        # Compute logits against all gathered features
        video_logits = -pairwise_dist(video_feats, all_text_feats, curv)
        text_logits = -pairwise_dist(text_feats, all_video_feats, curv)

        # Scale logits
        _scale = logit_scale
        video_logits = _scale * video_logits
        text_logits = _scale * text_logits

        # Targets shifted by rank (each GPU has different targets)
        batch_size = video_feats.shape[0]
        targets = torch.arange(batch_size, device=video_feats.device)
        targets = targets + batch_size * rank

        # Symmetric cross-entropy loss
        loss = 0.5 * (
            F.cross_entropy(video_logits, targets)
            + F.cross_entropy(text_logits, targets)
        )

        return {
            "contrastive_loss": loss,
            "video_logits": video_logits.detach(),
            "text_logits": text_logits.detach(),
            "logit_scale": _scale.detach() if torch.is_tensor(_scale) else _scale,
        }
