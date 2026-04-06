"""
Unit tests for gradient flow through the model.

Verifies that gradients properly flow through projection heads
while the encoder remains frozen.
"""
import pytest
import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.projection_heads import HyperbolicProjectionHead
from models.hyperbolic_encoder import HyperbolicVideoTextModel


class MockEncoder(nn.Module):
    """Mock encoder for testing without loading actual model."""

    def __init__(self, hidden_dim: int = 3584):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.model = nn.Linear(100, hidden_dim)

    def encode_vision(self, pixel_values):
        batch_size = len(pixel_values) if isinstance(pixel_values, list) else pixel_values.shape[0]
        return torch.randn(batch_size, self.hidden_dim, requires_grad=False)

    def encode_text(self, texts):
        batch_size = len(texts)
        return torch.randn(batch_size, self.hidden_dim, requires_grad=False)


class TestProjectionHeadGradients:
    """Tests for gradient flow through projection heads."""

    def test_gradients_flow_through_mlp(self):
        """Test that gradients flow through the MLP layers."""
        proj = HyperbolicProjectionHead(
            input_dim=3584,
            hidden_dim=2048,
            output_dim=512,
        )

        x = torch.randn(4, 3584)
        y = proj(x)
        loss = y.sum()
        loss.backward()

        # Check gradients exist for all parameters
        for name, param in proj.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert param.grad.abs().sum() > 0, f"Zero gradient for {name}"

    def test_input_gradients(self):
        """Test that gradients can flow back to input."""
        proj = HyperbolicProjectionHead()

        x = torch.randn(4, 3584, requires_grad=True)
        y = proj(x)
        loss = y.sum()
        loss.backward()

        assert x.grad is not None
        assert x.grad.abs().sum() > 0


class TestHyperbolicModelGradients:
    """Tests for gradient flow through HyperbolicVideoTextModel."""

    def test_gradients_flow_to_projection_heads(self):
        """Test that gradients flow through all projection heads."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        # Create dummy inputs
        videos = [torch.randn(32, 3, 224, 224) for _ in range(2)]
        coarse_texts = ["test coarse 1", "test coarse 2"]
        fine_texts = ["test fine 1", "test fine 2"]

        # Forward pass
        video_feats = model.encode_video(videos)
        coarse_feats = model.encode_coarse_text(coarse_texts)
        fine_feats = model.encode_fine_text(fine_texts)

        # Backward pass
        loss = video_feats.sum() + coarse_feats.sum() + fine_feats.sum()
        loss.backward()

        # Check gradients for video projection
        for name, param in model.video_proj.named_parameters():
            assert param.grad is not None, f"No gradient for video_proj.{name}"
            assert param.grad.abs().sum() > 0, f"Zero gradient for video_proj.{name}"

        # Check gradients for coarse text projection
        for name, param in model.coarse_text_proj.named_parameters():
            assert param.grad is not None, f"No gradient for coarse_text_proj.{name}"
            assert param.grad.abs().sum() > 0, f"Zero gradient for coarse_text_proj.{name}"

        # Check gradients for fine text projection
        for name, param in model.fine_text_proj.named_parameters():
            assert param.grad is not None, f"No gradient for fine_text_proj.{name}"
            assert param.grad.abs().sum() > 0, f"Zero gradient for fine_text_proj.{name}"

    def test_encoder_is_frozen(self):
        """Test that encoder parameters don't receive gradients."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        # Check all encoder params are frozen
        for param in model.encoder.model.parameters():
            assert not param.requires_grad, "Encoder parameter should be frozen"

    def test_learnable_params_have_gradients(self):
        """Test that learnable scalar parameters receive gradients."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        # Forward pass
        videos = [torch.randn(32, 3, 224, 224) for _ in range(2)]
        video_feats = model.encode_video(videos)

        # Backward pass
        loss = video_feats.sum()
        loss.backward()

        # Check scalar parameters
        assert model.video_alpha.grad is not None, "No gradient for video_alpha"
        assert model.curv.grad is not None, "No gradient for curv"

    def test_gradient_direction(self):
        """Test that gradient update moves parameters in correct direction."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        # Get initial parameter values
        initial_weights = {
            name: param.clone() for name, param in model.named_parameters()
            if param.requires_grad
        }

        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        # Forward pass
        videos = [torch.randn(32, 3, 224, 224) for _ in range(2)]
        video_feats = model.encode_video(videos)

        # Backward pass
        loss = video_feats.sum()
        loss.backward()

        # Optimizer step
        optimizer.step()

        # Check that weights changed
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert not torch.allclose(param, initial_weights[name]), \
                    f"Parameter {name} didn't change after optimizer step"


class TestGradientWithLoss:
    """Tests for gradient flow with actual loss functions."""

    def test_gradients_with_contrastive_loss(self):
        """Test gradient flow with hyperbolic contrastive loss."""
        from losses.contrastive_loss import HyperbolicContrastiveLoss

        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)
        loss_fn = HyperbolicContrastiveLoss()

        # Forward pass
        videos = [torch.randn(32, 3, 224, 224) for _ in range(4)]
        texts = ["test text"] * 4

        video_feats = model.encode_video(videos)
        text_feats = model.encode_fine_text(texts)

        # Compute loss
        loss_dict = loss_fn(
            video_feats=video_feats,
            text_feats=text_feats,
            curv=model.curv.exp(),
            logit_scale=model.logit_scale.exp(),
        )

        # Backward pass
        loss_dict["contrastive_loss"].backward()

        # Check gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"

    def test_gradients_with_entailment_loss(self):
        """Test gradient flow with hierarchical entailment loss."""
        from losses.entailment_loss import HierarchicalEntailmentLoss

        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)
        loss_fn = HierarchicalEntailmentLoss()

        # Forward pass
        videos = [torch.randn(32, 3, 224, 224) for _ in range(4)]
        coarse_texts = ["coarse text"] * 4
        fine_texts = ["fine text"] * 4

        video_feats = model.encode_video(videos)
        coarse_feats = model.encode_coarse_text(coarse_texts)
        fine_feats = model.encode_fine_text(fine_texts)

        # Compute loss
        loss_dict = loss_fn(
            coarse_feats=coarse_feats,
            fine_feats=fine_feats,
            video_feats=video_feats,
            curv=model.curv.exp(),
        )

        # Backward pass (sum all entailment losses)
        total_loss = (
            loss_dict["entailment_coarse_fine"] +
            loss_dict["entailment_fine_video"] +
            loss_dict["entailment_coarse_video"]
        )
        total_loss.backward()

        # Check gradients
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
