"""
MLP projection heads for mapping embeddings to hyperbolic space.

Each projection head is a 2-layer MLP that projects from the encoder's
hidden dimension to the hyperbolic embedding dimension.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class HyperbolicProjectionHead(nn.Module):
    """
    MLP projection head that maps Euclidean embeddings to a lower-dimensional
    space before lifting to the hyperboloid via exponential map.

    Architecture: Linear -> LayerNorm -> GELU -> Dropout -> Linear

    Args:
        input_dim: Input dimension (e.g., 3584 for Qwen2-VL-7B)
        hidden_dim: Hidden dimension of the MLP
        output_dim: Output dimension (embed_dim for hyperbolic space)
        dropout: Dropout probability
    """

    def __init__(
        self,
        input_dim: int = 3584,
        hidden_dim: int = 2048,
        output_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
        )

        # CLIP-style initialization for better training dynamics
        self._init_weights()

    def _init_weights(self):
        """Initialize weights using CLIP-style initialization."""
        # First linear layer
        nn.init.normal_(self.mlp[0].weight, std=self.input_dim**-0.5)
        nn.init.zeros_(self.mlp[0].bias)

        # LayerNorm (default init is fine)

        # Second linear layer
        nn.init.normal_(self.mlp[4].weight, std=self.hidden_dim**-0.5)
        nn.init.zeros_(self.mlp[4].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project input embeddings through the MLP.

        Args:
            x: Input tensor of shape (B, input_dim)

        Returns:
            Projected tensor of shape (B, output_dim)
        """
        return self.mlp(x)

    def extra_repr(self) -> str:
        return f"input_dim={self.input_dim}, hidden_dim={self.hidden_dim}, output_dim={self.output_dim}"
