"""
Unit tests for backward pass verification.

Ensures that the correct weights update during training.
"""
import pytest
import torch
import torch.nn as nn

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.hyperbolic_encoder import HyperbolicVideoTextModel
from losses.combined_loss import HyperbolicVideoTextLoss


class MockEncoder(nn.Module):
    """Mock encoder for testing."""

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


class TestBackwardPass:
    """Tests for backward pass behavior."""

    def test_trainable_weights_update(self):
        """Test that trainable weights update after backward pass."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)
        loss_fn = HyperbolicVideoTextLoss()

        # Save initial weights
        initial_weights = {
            n: p.clone() for n, p in model.named_parameters() if p.requires_grad
        }

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        # Forward pass
        videos = [torch.randn(32, 3, 224, 224) for _ in range(4)]
        coarse_texts = ["coarse text"] * 4
        fine_texts = ["fine text"] * 4

        video_feats = model.encode_video(videos)
        coarse_feats = model.encode_coarse_text(coarse_texts)
        fine_feats = model.encode_fine_text(fine_texts)

        # Compute loss
        loss_dict = loss_fn(
            video_feats=video_feats,
            coarse_feats=coarse_feats,
            fine_feats=fine_feats,
            curv=model.curv.exp(),
            logit_scale=model.logit_scale.exp(),
        )

        # Backward pass
        loss_dict["loss"].backward()
        optimizer.step()

        # Check weights changed
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert not torch.allclose(param, initial_weights[name]), \
                    f"Parameter {name} didn't update after backward pass"

    def test_frozen_weights_dont_update(self):
        """Test that frozen encoder weights don't update."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)
        loss_fn = HyperbolicVideoTextLoss()

        # Save initial encoder weights
        initial_encoder_weights = {
            n: p.clone() for n, p in model.encoder.model.named_parameters()
        }

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        # Forward pass
        videos = [torch.randn(32, 3, 224, 224) for _ in range(4)]
        coarse_texts = ["coarse text"] * 4
        fine_texts = ["fine text"] * 4

        video_feats = model.encode_video(videos)
        coarse_feats = model.encode_coarse_text(coarse_texts)
        fine_feats = model.encode_fine_text(fine_texts)

        # Compute loss
        loss_dict = loss_fn(
            video_feats=video_feats,
            coarse_feats=coarse_feats,
            fine_feats=fine_feats,
            curv=model.curv.exp(),
            logit_scale=model.logit_scale.exp(),
        )

        # Backward pass
        loss_dict["loss"].backward()
        optimizer.step()

        # Check encoder weights didn't change
        for name, param in model.encoder.model.named_parameters():
            assert torch.allclose(param, initial_encoder_weights[name]), \
                f"Encoder parameter {name} should not have changed"

    def test_multiple_backward_passes(self):
        """Test that multiple backward passes accumulate correctly."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)
        loss_fn = HyperbolicVideoTextLoss()

        # Get initial curvature
        initial_curv = model.curv.clone()

        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        # Multiple training steps
        for _ in range(3):
            optimizer.zero_grad()

            videos = [torch.randn(32, 3, 224, 224) for _ in range(4)]
            coarse_texts = ["coarse text"] * 4
            fine_texts = ["fine text"] * 4

            video_feats = model.encode_video(videos)
            coarse_feats = model.encode_coarse_text(coarse_texts)
            fine_feats = model.encode_fine_text(fine_texts)

            loss_dict = loss_fn(
                video_feats=video_feats,
                coarse_feats=coarse_feats,
                fine_feats=fine_feats,
                curv=model.curv.exp(),
                logit_scale=model.logit_scale.exp(),
            )

            loss_dict["loss"].backward()
            optimizer.step()

        # Curvature should have changed after multiple steps
        assert not torch.allclose(model.curv, initial_curv)


class TestGradientZeroing:
    """Tests for proper gradient zeroing behavior."""

    def test_gradients_zeroed_between_steps(self):
        """Test that gradients are properly zeroed between steps."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)
        loss_fn = HyperbolicVideoTextLoss()

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        # First step
        optimizer.zero_grad()
        videos = [torch.randn(32, 3, 224, 224) for _ in range(4)]
        video_feats = model.encode_video(videos)
        loss = video_feats.sum()
        loss.backward()

        # Record gradient magnitude after first backward
        grad_mag_1 = model.curv.grad.abs().item()

        # Zero gradients
        optimizer.zero_grad()

        # Check gradients are zeroed
        assert model.curv.grad is None or model.curv.grad.abs().item() == 0

        # Second step
        videos = [torch.randn(32, 3, 224, 224) for _ in range(4)]
        video_feats = model.encode_video(videos)
        loss = video_feats.sum()
        loss.backward()

        # Gradient should be independent of first step
        grad_mag_2 = model.curv.grad.abs().item()

        # They shouldn't be exactly the same (different random inputs)
        # and grad_mag_2 should not be sum of grad_mag_1 + something
        assert grad_mag_2 != pytest.approx(grad_mag_1 * 2, rel=0.1)


class TestMixedPrecision:
    """Tests for mixed precision training compatibility."""

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_amp_backward_pass(self):
        """Test backward pass with automatic mixed precision."""
        from torch.cuda.amp import autocast, GradScaler

        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder).cuda()
        loss_fn = HyperbolicVideoTextLoss()
        scaler = GradScaler()

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        # Forward pass with autocast
        with autocast():
            videos = [torch.randn(32, 3, 224, 224).cuda() for _ in range(4)]
            coarse_texts = ["coarse text"] * 4
            fine_texts = ["fine text"] * 4

            video_feats = model.encode_video(videos)
            coarse_feats = model.encode_coarse_text(coarse_texts)
            fine_feats = model.encode_fine_text(fine_texts)

            loss_dict = loss_fn(
                video_feats=video_feats,
                coarse_feats=coarse_feats,
                fine_feats=fine_feats,
                curv=model.curv.exp(),
                logit_scale=model.logit_scale.exp(),
            )

        # Backward pass with scaler
        scaler.scale(loss_dict["loss"]).backward()
        scaler.step(optimizer)
        scaler.update()

        # Check gradients exist
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"No gradient for {name} in AMP"


class TestParameterClamping:
    """Tests for parameter clamping during backward pass."""

    def test_curvature_clamping(self):
        """Test that curvature stays within valid range after updates."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder, curv_init=1.0)
        loss_fn = HyperbolicVideoTextLoss()

        optimizer = torch.optim.SGD(model.parameters(), lr=10.0)  # Large LR to test clamping

        # Multiple aggressive updates
        for _ in range(10):
            optimizer.zero_grad()
            model.clamp_parameters()

            videos = [torch.randn(32, 3, 224, 224) for _ in range(4)]
            video_feats = model.encode_video(videos)
            loss = video_feats.sum()
            loss.backward()
            optimizer.step()
            model.clamp_parameters()

        # Curvature should be clamped
        curv_value = model.curv.item()
        assert curv_value >= model._curv_minmax["min"]
        assert curv_value <= model._curv_minmax["max"]

    def test_alpha_clamping(self):
        """Test that alpha values stay within valid range."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        optimizer = torch.optim.SGD(model.parameters(), lr=10.0)

        # Try to push alpha above 0
        for _ in range(10):
            optimizer.zero_grad()

            # Set gradient to push alpha up
            model.video_alpha.grad = torch.tensor(-10.0)
            optimizer.step()
            model.clamp_parameters()

        # Alpha should be clamped to <= 0
        assert model.video_alpha.item() <= 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
