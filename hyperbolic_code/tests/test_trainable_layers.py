"""
Unit tests for verifying which layers are trainable vs frozen.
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
    """Mock encoder for testing."""

    def __init__(self, hidden_dim: int = 3584):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Simulate a large encoder with many parameters
        self.model = nn.Sequential(
            nn.Linear(100, 1024),
            nn.ReLU(),
            nn.Linear(1024, hidden_dim),
        )

    def encode_vision(self, pixel_values):
        batch_size = len(pixel_values) if isinstance(pixel_values, list) else pixel_values.shape[0]
        return torch.randn(batch_size, self.hidden_dim, requires_grad=False)

    def encode_text(self, texts):
        batch_size = len(texts)
        return torch.randn(batch_size, self.hidden_dim, requires_grad=False)


class TestTrainableParameters:
    """Tests for identifying trainable parameters."""

    def test_projection_head_all_trainable(self):
        """Test that all projection head parameters are trainable."""
        proj = HyperbolicProjectionHead()

        for name, param in proj.named_parameters():
            assert param.requires_grad, f"Parameter {name} should be trainable"

    def test_model_trainable_params_list(self):
        """Test that we can get a list of trainable parameters."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]

        # Should include projection heads
        assert any("video_proj" in n for n in trainable_names)
        assert any("coarse_text_proj" in n for n in trainable_names)
        assert any("fine_text_proj" in n for n in trainable_names)

        # Should include learnable scalars
        assert "curv" in trainable_names
        assert "logit_scale" in trainable_names
        assert "video_alpha" in trainable_names
        assert "coarse_text_alpha" in trainable_names
        assert "fine_text_alpha" in trainable_names

    def test_encoder_not_trainable(self):
        """Test that encoder parameters are not trainable."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]

        # Should NOT include encoder
        assert not any("encoder.model" in n for n in trainable_names)

    def test_encoder_frozen_after_init(self):
        """Test that encoder is frozen after model initialization."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        for name, param in model.encoder.model.named_parameters():
            assert not param.requires_grad, f"Encoder param {name} should be frozen"

    def test_encoder_stays_frozen_during_training(self):
        """Test that encoder stays frozen when model is set to train mode."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        # Set to train mode
        model.train()

        # Encoder should still be frozen
        for param in model.encoder.model.parameters():
            assert not param.requires_grad


class TestParameterCount:
    """Tests for parameter count verification."""

    def test_projection_head_parameter_count(self):
        """Test parameter count of a single projection head."""
        proj = HyperbolicProjectionHead(
            input_dim=3584,
            hidden_dim=2048,
            output_dim=512,
        )

        param_count = sum(p.numel() for p in proj.parameters())

        # Calculate expected:
        # Linear1: 3584 * 2048 + 2048 = 7,342,080
        # LayerNorm: 2048 * 2 = 4,096
        # Linear2: 2048 * 512 + 512 = 1,049,088
        # Total: ~8.4M
        expected_count = (3584 * 2048 + 2048) + (2048 * 2) + (2048 * 512 + 512)

        assert param_count == expected_count

    def test_total_trainable_parameter_count(self):
        """Test total trainable parameter count is reasonable."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

        # 3 MLPs * ~8.4M + 5 scalars = ~25.2M
        # Should be roughly in this range
        assert 20_000_000 < trainable_count < 30_000_000

    def test_frozen_parameter_count(self):
        """Test frozen parameter count matches encoder."""
        encoder = MockEncoder()
        encoder_param_count = sum(p.numel() for p in encoder.model.parameters())

        model = HyperbolicVideoTextModel(encoder)
        frozen_count = sum(
            p.numel() for p in model.encoder.model.parameters()
            if not p.requires_grad
        )

        assert frozen_count == encoder_param_count


class TestGetTrainableStateDict:
    """Tests for trainable state dict extraction."""

    def test_get_trainable_state_dict(self):
        """Test extracting trainable state dict."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        state_dict = model.get_trainable_state_dict()

        # Check it contains expected keys
        assert any("video_proj" in k for k in state_dict.keys())
        assert any("coarse_text_proj" in k for k in state_dict.keys())
        assert any("fine_text_proj" in k for k in state_dict.keys())
        assert "curv" in state_dict
        assert "logit_scale" in state_dict

        # Check it does NOT contain encoder keys
        assert not any("encoder.model" in k for k in state_dict.keys())

    def test_load_trainable_state_dict(self):
        """Test loading trainable state dict."""
        encoder = MockEncoder()
        model1 = HyperbolicVideoTextModel(encoder)
        model2 = HyperbolicVideoTextModel(encoder)

        # Modify model1's parameters
        with torch.no_grad():
            model1.curv.fill_(999.0)
            model1.video_alpha.fill_(888.0)

        # Get state dict from model1
        state_dict = model1.get_trainable_state_dict()

        # Load into model2
        model2.load_trainable_state_dict(state_dict)

        # Verify values match
        assert model2.curv.item() == 999.0
        assert model2.video_alpha.item() == 888.0


class TestEncoderEvalMode:
    """Tests for encoder eval mode behavior."""

    def test_encoder_in_eval_mode_after_train(self):
        """Test that encoder stays in eval mode after model.train()."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        # Set model to train mode
        model.train()

        # Encoder should still be in eval mode
        assert not model.encoder.model.training

    def test_projection_heads_in_train_mode(self):
        """Test that projection heads are in train mode after model.train()."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        model.train()

        assert model.video_proj.training
        assert model.coarse_text_proj.training
        assert model.fine_text_proj.training


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
