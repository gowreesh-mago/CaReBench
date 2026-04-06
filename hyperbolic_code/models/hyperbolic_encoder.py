"""
HyperbolicVideoTextModel: Wraps a frozen video-text encoder with hyperbolic projection.

This model implements hierarchical entailment in hyperbolic space:
    Coarse-grained captions -> Fine-grained captions -> Video
"""
from __future__ import annotations

import math
from typing import List, Optional, Union

import torch
import torch.nn as nn

from .projection_heads import HyperbolicProjectionHead
from .lorentz_ops import exp_map0


class HyperbolicVideoTextModel(nn.Module):
    """
    Hyperbolic video-text model with hierarchical entailment.

    Wraps a frozen video-text encoder (e.g., EncoderForCaRe) and adds
    trainable projection heads that map embeddings to hyperbolic space.

    Hierarchy: Coarse-grained text -> Fine-grained text -> Video
    (Most general to most specific)

    Args:
        encoder: Frozen video-text encoder with encode_vision() and encode_text() methods
        input_dim: Hidden dimension of the encoder (e.g., 3584 for Qwen2-VL-7B)
        hidden_dim: Hidden dimension of projection MLPs
        embed_dim: Output dimension in hyperbolic space
        curv_init: Initial curvature value
        learn_curv: Whether to learn the curvature parameter
        dropout: Dropout probability for projection heads
    """

    def __init__(
        self,
        encoder: nn.Module,
        input_dim: int = 3584,
        hidden_dim: int = 2048,
        embed_dim: int = 512,
        curv_init: float = 1.0,
        learn_curv: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.encoder = encoder
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.embed_dim = embed_dim

        # Freeze the encoder
        self._freeze_encoder()

        # Separate projection heads for video, coarse text, fine text
        self.video_proj = HyperbolicProjectionHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=embed_dim,
            dropout=dropout,
        )
        self.coarse_text_proj = HyperbolicProjectionHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=embed_dim,
            dropout=dropout,
        )
        self.fine_text_proj = HyperbolicProjectionHead(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=embed_dim,
            dropout=dropout,
        )

        # Learnable curvature (stored in log-space for numerical stability)
        # Actual curvature is curv.exp()
        self.curv = nn.Parameter(
            torch.tensor(curv_init).log(), requires_grad=learn_curv
        )
        # Clamping bounds for curvature to prevent training instability
        self._curv_minmax = {
            "max": math.log(curv_init * 10),
            "min": math.log(curv_init / 10),
        }

        # Learnable scaling factors (alpha) for each modality
        # Initialized to embed_dim^{-0.5} to ensure unit norm at initialization
        # Stored in log-space, actual scale is alpha.exp()
        self.video_alpha = nn.Parameter(torch.tensor(embed_dim**-0.5).log())
        self.coarse_text_alpha = nn.Parameter(torch.tensor(embed_dim**-0.5).log())
        self.fine_text_alpha = nn.Parameter(torch.tensor(embed_dim**-0.5).log())

        # Learnable logit scale (temperature) for contrastive loss
        self.logit_scale = nn.Parameter(torch.tensor(1 / 0.07).log())

    def _freeze_encoder(self):
        """Freeze all encoder parameters and set to eval mode."""
        if hasattr(self.encoder, 'model'):
            for param in self.encoder.model.parameters():
                param.requires_grad = False
            self.encoder.model.eval()
        else:
            # Fallback for different encoder structures
            for param in self.encoder.parameters():
                param.requires_grad = False
            self.encoder.eval()

    @property
    def device(self) -> torch.device:
        """Return the device of the model."""
        return self.logit_scale.device

    def clamp_parameters(self):
        """Clamp learnable parameters to valid ranges."""
        # Curvature
        self.curv.data = torch.clamp(
            self.curv.data,
            min=self._curv_minmax["min"],
            max=self._curv_minmax["max"],
        )
        # Alpha values should not up-scale (exp(alpha) <= 1)
        self.video_alpha.data = torch.clamp(self.video_alpha.data, max=0.0)
        self.coarse_text_alpha.data = torch.clamp(self.coarse_text_alpha.data, max=0.0)
        self.fine_text_alpha.data = torch.clamp(self.fine_text_alpha.data, max=0.0)
        # Logit scale (exp(logit_scale) <= 100)
        self.logit_scale.data = torch.clamp(self.logit_scale.data, max=4.6052)

    def encode_video(
        self,
        pixel_values: Union[torch.Tensor, List[torch.Tensor]],
        project: bool = True,
    ) -> torch.Tensor:
        """
        Extract video embeddings and optionally project to hyperbolic space.

        Args:
            pixel_values: Video frames tensor of shape (B, T, C, H, W) or list of tensors
            project: Whether to project to hyperbolic space

        Returns:
            Video features of shape (B, embed_dim) on the hyperboloid if project=True,
            otherwise Euclidean features of shape (B, embed_dim)
        """
        # Get Euclidean features from frozen encoder
        with torch.no_grad():
            euclidean_feats = self.encoder.encode_vision(pixel_values)

        # Project through trainable MLP
        projected_feats = self.video_proj(euclidean_feats)

        if project:
            # Scale and lift to hyperboloid
            projected_feats = projected_feats * self.video_alpha.exp()
            with torch.autocast(self.device.type, dtype=torch.float32):
                projected_feats = exp_map0(projected_feats, self.curv.exp())

        return projected_feats

    def encode_coarse_text(
        self,
        texts: Union[str, List[str]],
        project: bool = True,
    ) -> torch.Tensor:
        """
        Extract coarse-grained text embeddings and optionally project to hyperbolic space.

        Args:
            texts: Text string or list of text strings
            project: Whether to project to hyperbolic space

        Returns:
            Text features of shape (B, embed_dim) on the hyperboloid if project=True,
            otherwise Euclidean features of shape (B, embed_dim)
        """
        if isinstance(texts, str):
            texts = [texts]

        # Get Euclidean features from frozen encoder
        with torch.no_grad():
            euclidean_feats = self.encoder.encode_text(texts)

        # Project through trainable MLP
        projected_feats = self.coarse_text_proj(euclidean_feats)

        if project:
            # Scale and lift to hyperboloid
            projected_feats = projected_feats * self.coarse_text_alpha.exp()
            with torch.autocast(self.device.type, dtype=torch.float32):
                projected_feats = exp_map0(projected_feats, self.curv.exp())

        return projected_feats

    def encode_fine_text(
        self,
        texts: Union[str, List[str]],
        project: bool = True,
    ) -> torch.Tensor:
        """
        Extract fine-grained text embeddings and optionally project to hyperbolic space.

        Args:
            texts: Text string or list of text strings
            project: Whether to project to hyperbolic space

        Returns:
            Text features of shape (B, embed_dim) on the hyperboloid if project=True,
            otherwise Euclidean features of shape (B, embed_dim)
        """
        if isinstance(texts, str):
            texts = [texts]

        # Get Euclidean features from frozen encoder
        with torch.no_grad():
            euclidean_feats = self.encoder.encode_text(texts)

        # Project through trainable MLP
        projected_feats = self.fine_text_proj(euclidean_feats)

        if project:
            # Scale and lift to hyperboloid
            projected_feats = projected_feats * self.fine_text_alpha.exp()
            with torch.autocast(self.device.type, dtype=torch.float32):
                projected_feats = exp_map0(projected_feats, self.curv.exp())

        return projected_feats

    def get_trainable_params(self) -> List[nn.Parameter]:
        """Get list of trainable parameters."""
        params = []
        for name, param in self.named_parameters():
            if param.requires_grad:
                params.append(param)
        return params

    def get_trainable_state_dict(self) -> dict:
        """Get state dict containing only trainable parameters."""
        return {
            name: param.data.clone()
            for name, param in self.named_parameters()
            if param.requires_grad
        }

    def load_trainable_state_dict(self, state_dict: dict, strict: bool = True):
        """Load trainable parameters from state dict."""
        missing_keys = []
        unexpected_keys = []

        for name, param in self.named_parameters():
            if param.requires_grad:
                if name in state_dict:
                    param.data.copy_(state_dict[name])
                elif strict:
                    missing_keys.append(name)

        if strict:
            for name in state_dict:
                found = False
                for pname, param in self.named_parameters():
                    if pname == name and param.requires_grad:
                        found = True
                        break
                if not found:
                    unexpected_keys.append(name)

        if strict and (missing_keys or unexpected_keys):
            raise RuntimeError(
                f"Error loading state dict. Missing keys: {missing_keys}, "
                f"Unexpected keys: {unexpected_keys}"
            )

    def forward(
        self,
        pixel_values: Union[torch.Tensor, List[torch.Tensor]],
        coarse_texts: List[str],
        fine_texts: List[str],
        has_coarse: Optional[torch.Tensor] = None,
        has_fine: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass that encodes video and text, returning features.

        This is primarily for inference. For training, use the separate
        encode_* methods with the loss functions.

        Args:
            pixel_values: Video frames
            coarse_texts: Coarse-grained captions
            fine_texts: Fine-grained captions
            has_coarse: Boolean mask indicating which samples have coarse captions
            has_fine: Boolean mask indicating which samples have fine captions

        Returns:
            Dictionary containing encoded features and parameters
        """
        # Clamp parameters
        self.clamp_parameters()

        # Encode all modalities
        video_feats = self.encode_video(pixel_values, project=True)
        coarse_feats = self.encode_coarse_text(coarse_texts, project=True)
        fine_feats = self.encode_fine_text(fine_texts, project=True)

        return {
            "video_feats": video_feats,
            "coarse_feats": coarse_feats,
            "fine_feats": fine_feats,
            "curv": self.curv.exp(),
            "logit_scale": self.logit_scale.exp(),
            "has_coarse": has_coarse,
            "has_fine": has_fine,
        }

    def train(self, mode: bool = True):
        """
        Set training mode, keeping encoder frozen.

        Args:
            mode: Whether to set training mode
        """
        super().train(mode)
        # Always keep encoder in eval mode
        if hasattr(self.encoder, 'model'):
            self.encoder.model.eval()
        else:
            self.encoder.eval()
        return self

    def extra_repr(self) -> str:
        return (
            f"input_dim={self.input_dim}, hidden_dim={self.hidden_dim}, "
            f"embed_dim={self.embed_dim}, curv_init={self.curv.exp().item():.4f}"
        )
