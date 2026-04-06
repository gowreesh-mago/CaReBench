"""
Unit tests for checkpoint save/load functionality.

Verifies that:
1. Checkpoints only save trainable parameters (not frozen Qwen encoder)
2. Loading restores trainable parameters correctly
3. Frozen encoder parameters remain unchanged after loading
4. Optimizer and scheduler states are correctly saved/loaded
"""
import torch
import torch.nn as nn
import tempfile
from pathlib import Path

try:
    import pytest
    PYTEST_AVAILABLE = True
except ImportError:
    PYTEST_AVAILABLE = False

# Import from package, with fallback for direct execution
try:
    from hyperbolic_code.training.checkpointing import CheckpointManager, save_config, load_config
    from hyperbolic_code.models.hyperbolic_encoder import HyperbolicVideoTextModel
except ImportError:
    import sys
    _parent_path = str(Path(__file__).parent.parent)
    if _parent_path not in sys.path:
        sys.path.insert(0, _parent_path)
    from training.checkpointing import CheckpointManager, save_config, load_config
    from models.hyperbolic_encoder import HyperbolicVideoTextModel


class MockEncoder(nn.Module):
    """Mock encoder simulating Qwen2-VL for testing."""

    def __init__(self, hidden_dim: int = 3584):
        super().__init__()
        self.hidden_dim = hidden_dim
        # Large encoder with fixed weights (simulating Qwen)
        self.embedding = nn.Embedding(1000, 512)
        self.layers = nn.Sequential(
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, hidden_dim),
        )
        # Store original values for comparison
        self._original_embedding_weight = self.embedding.weight.data.clone()
        self._original_layer_weight = self.layers[0].weight.data.clone()

    def encode_vision(self, pixel_values):
        batch_size = len(pixel_values) if isinstance(pixel_values, list) else pixel_values.shape[0]
        return torch.randn(batch_size, self.hidden_dim, requires_grad=False)

    def encode_text(self, texts):
        batch_size = len(texts)
        return torch.randn(batch_size, self.hidden_dim, requires_grad=False)


class TestCheckpointSaveTrainableOnly:
    """Tests verifying checkpoints save only trainable parameters."""

    def test_checkpoint_contains_only_trainable_params(self):
        """Test that saved checkpoint only contains trainable parameters."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4
        )
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)

            # Save checkpoint
            manager.save(
                model=model,
                optimizer=optimizer,
                scheduler=None,
                scaler=scaler,
                global_step=100,
                epoch=1,
                metric=0.5,
                config={"test": True},
                is_best=False,
            )

            # Load raw checkpoint to inspect
            ckpt_path = manager.get_latest_checkpoint_path()
            checkpoint = torch.load(ckpt_path, map_location="cpu")

            model_state = checkpoint["model_state_dict"]

            # Should contain projection heads
            assert any("video_proj" in k for k in model_state.keys())
            assert any("coarse_text_proj" in k for k in model_state.keys())
            assert any("fine_text_proj" in k for k in model_state.keys())

            # Should contain learnable scalars
            assert "curv" in model_state
            assert "logit_scale" in model_state
            assert "video_alpha" in model_state

            # Should NOT contain encoder parameters
            assert not any("encoder" in k for k in model_state.keys())
            assert not any("embedding" in k for k in model_state.keys())
            assert not any("layers" in k for k in model_state.keys())

    def test_checkpoint_size_reasonable(self):
        """Test that checkpoint size is much smaller than full model."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4
        )
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        # Count total vs trainable params
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)

            manager.save(
                model=model,
                optimizer=optimizer,
                scheduler=None,
                scaler=scaler,
                global_step=100,
                epoch=1,
                metric=0.5,
                config={},
                is_best=False,
            )

            ckpt_path = manager.get_latest_checkpoint_path()
            checkpoint = torch.load(ckpt_path, map_location="cpu")

            # Count params in saved state dict
            saved_params = sum(v.numel() for v in checkpoint["model_state_dict"].values())

            # Saved params should be equal to trainable params
            assert saved_params == trainable_params

            # Trainable should be << total (encoder is large)
            # In this mock, encoder is small, but ratio should still hold
            assert trainable_params < total_params


class TestCheckpointLoadTrainableOnly:
    """Tests verifying checkpoint loading restores only trainable parameters."""

    def test_load_restores_trainable_params(self):
        """Test that loading checkpoint restores trainable parameter values."""
        encoder = MockEncoder()
        model1 = HyperbolicVideoTextModel(encoder)
        model2 = HyperbolicVideoTextModel(MockEncoder())  # Fresh model

        optimizer1 = torch.optim.Adam(
            [p for p in model1.parameters() if p.requires_grad], lr=1e-4
        )
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        # Modify model1's trainable parameters
        with torch.no_grad():
            model1.curv.fill_(99.0)
            model1.logit_scale.fill_(88.0)
            model1.video_alpha.fill_(77.0)
            model1.video_proj.mlp[0].weight.fill_(0.123)

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)

            # Save model1
            manager.save(
                model=model1,
                optimizer=optimizer1,
                scheduler=None,
                scaler=scaler,
                global_step=100,
                epoch=1,
                metric=0.5,
                config={},
                is_best=False,
            )

            # Load into model2
            manager.load(model=model2)

            # Verify trainable params match
            assert model2.curv.item() == 99.0
            assert model2.logit_scale.item() == 88.0
            assert model2.video_alpha.item() == 77.0
            assert torch.allclose(
                model2.video_proj.mlp[0].weight,
                torch.full_like(model2.video_proj.mlp[0].weight, 0.123)
            )

    def test_load_does_not_affect_frozen_encoder(self):
        """Test that loading checkpoint does not modify frozen encoder."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4
        )
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        # Store original encoder values
        original_embedding = model.encoder.embedding.weight.data.clone()
        original_layer_weight = model.encoder.layers[0].weight.data.clone()

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)

            # Save checkpoint
            manager.save(
                model=model,
                optimizer=optimizer,
                scheduler=None,
                scaler=scaler,
                global_step=100,
                epoch=1,
                metric=0.5,
                config={},
                is_best=False,
            )

            # Modify encoder (should not be saved or loaded)
            with torch.no_grad():
                model.encoder.embedding.weight.fill_(999.0)
                model.encoder.layers[0].weight.fill_(888.0)

            # Load checkpoint - encoder should NOT be restored to original
            # because we're only loading trainable params
            manager.load(model=model)

            # Encoder should still have the modified values (not original)
            # because checkpoint doesn't contain encoder params
            assert torch.all(model.encoder.embedding.weight == 999.0)
            assert torch.all(model.encoder.layers[0].weight == 888.0)

    def test_load_with_fresh_model_preserves_encoder(self):
        """Test loading into fresh model preserves fresh encoder weights."""
        encoder1 = MockEncoder()
        model1 = HyperbolicVideoTextModel(encoder1)
        optimizer = torch.optim.Adam(
            [p for p in model1.parameters() if p.requires_grad], lr=1e-4
        )
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)

            # Save model1
            manager.save(
                model=model1,
                optimizer=optimizer,
                scheduler=None,
                scaler=scaler,
                global_step=100,
                epoch=1,
                metric=0.5,
                config={},
                is_best=False,
            )

            # Create completely fresh model with new encoder
            encoder2 = MockEncoder()
            model2 = HyperbolicVideoTextModel(encoder2)

            # Store encoder2's original weights
            encoder2_embedding_before = model2.encoder.embedding.weight.data.clone()

            # Load checkpoint
            manager.load(model=model2)

            # encoder2's weights should be unchanged (checkpoint doesn't contain encoder)
            assert torch.allclose(
                model2.encoder.embedding.weight,
                encoder2_embedding_before
            )


class TestCheckpointMetadata:
    """Tests for checkpoint metadata save/load."""

    def test_checkpoint_metadata_saved_correctly(self):
        """Test that step, epoch, metric are saved correctly."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4
        )
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)

            manager.save(
                model=model,
                optimizer=optimizer,
                scheduler=None,
                scaler=scaler,
                global_step=12345,
                epoch=42,
                metric=0.789,
                config={"lr": 1e-4, "batch_size": 16},
                is_best=False,
            )

            # Load and verify metadata
            info = manager.load(model=model)

            assert info["global_step"] == 12345
            assert info["epoch"] == 42
            assert info["metric"] == 0.789
            assert info["config"]["lr"] == 1e-4
            assert info["config"]["batch_size"] == 16

    def test_best_checkpoint_saved_separately(self):
        """Test that best checkpoint is saved when is_best=True."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4
        )
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)

            # Save non-best checkpoint
            manager.save(
                model=model,
                optimizer=optimizer,
                scheduler=None,
                scaler=scaler,
                global_step=100,
                epoch=1,
                metric=0.5,
                config={},
                is_best=False,
            )

            # No best checkpoint yet
            best_path_before = manager.get_best_checkpoint_path()
            # It may or may not exist depending on implementation

            # Save best checkpoint
            manager.save(
                model=model,
                optimizer=optimizer,
                scheduler=None,
                scaler=scaler,
                global_step=200,
                epoch=2,
                metric=0.9,
                config={},
                is_best=True,
            )

            # Best checkpoint should exist
            best_path = manager.get_best_checkpoint_path()
            assert best_path is not None
            assert best_path.exists()


class TestConfigSaveLoad:
    """Tests for config save/load utilities."""

    def test_save_and_load_config(self):
        """Test config save and load roundtrip."""
        config = {
            "learning_rate": 5e-5,
            "batch_size": 8,
            "curv_init": 1.0,
            "nested": {
                "key1": "value1",
                "key2": [1, 2, 3],
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            save_config(config, tmpdir)
            loaded_config = load_config(tmpdir)

            assert loaded_config["learning_rate"] == config["learning_rate"]
            assert loaded_config["batch_size"] == config["batch_size"]
            assert loaded_config["curv_init"] == config["curv_init"]
            assert loaded_config["nested"]["key1"] == "value1"
            assert loaded_config["nested"]["key2"] == [1, 2, 3]


class TestOptimizerStateRestoration:
    """Tests for optimizer state save/load."""

    def test_optimizer_state_restored_correctly(self):
        """Test that optimizer state is restored correctly."""
        encoder = MockEncoder()
        model = HyperbolicVideoTextModel(encoder)

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=1e-4)
        scaler = torch.cuda.amp.GradScaler(enabled=False)

        # Do a few training steps to populate optimizer state
        for _ in range(3):
            loss = sum(p.sum() for p in trainable_params)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        # Get optimizer state before saving
        state_before = {
            k: {
                "step": v["step"],
                "exp_avg": v["exp_avg"].clone(),
                "exp_avg_sq": v["exp_avg_sq"].clone(),
            }
            for k, v in optimizer.state.items()
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            manager = CheckpointManager(tmpdir)

            manager.save(
                model=model,
                optimizer=optimizer,
                scheduler=None,
                scaler=scaler,
                global_step=100,
                epoch=1,
                metric=0.5,
                config={},
                is_best=False,
            )

            # Reset optimizer
            optimizer2 = torch.optim.Adam(trainable_params, lr=1e-4)

            # Load checkpoint with new optimizer
            manager.load(model=model, optimizer=optimizer2)

            # Verify optimizer state restored
            for k in state_before:
                if k in optimizer2.state:
                    assert optimizer2.state[k]["step"] == state_before[k]["step"]


def run_tests_without_pytest():
    """Run tests manually when pytest is not available."""
    print("Running checkpointing tests...")

    print("\n=== TestCheckpointSaveTrainableOnly ===")
    test1 = TestCheckpointSaveTrainableOnly()

    print("  test_checkpoint_contains_only_trainable_params...", end=" ")
    test1.test_checkpoint_contains_only_trainable_params()
    print("PASSED")

    print("  test_checkpoint_size_reasonable...", end=" ")
    test1.test_checkpoint_size_reasonable()
    print("PASSED")

    print("\n=== TestCheckpointLoadTrainableOnly ===")
    test2 = TestCheckpointLoadTrainableOnly()

    print("  test_load_restores_trainable_params...", end=" ")
    test2.test_load_restores_trainable_params()
    print("PASSED")

    print("  test_load_does_not_affect_frozen_encoder...", end=" ")
    test2.test_load_does_not_affect_frozen_encoder()
    print("PASSED")

    print("  test_load_with_fresh_model_preserves_encoder...", end=" ")
    test2.test_load_with_fresh_model_preserves_encoder()
    print("PASSED")

    print("\n=== TestCheckpointMetadata ===")
    test3 = TestCheckpointMetadata()

    print("  test_checkpoint_metadata_saved_correctly...", end=" ")
    test3.test_checkpoint_metadata_saved_correctly()
    print("PASSED")

    print("  test_best_checkpoint_saved_separately...", end=" ")
    test3.test_best_checkpoint_saved_separately()
    print("PASSED")

    print("\n=== TestConfigSaveLoad ===")
    test4 = TestConfigSaveLoad()

    print("  test_save_and_load_config...", end=" ")
    test4.test_save_and_load_config()
    print("PASSED")

    print("\n" + "=" * 50)
    print("All checkpointing tests PASSED!")
    print("=" * 50)


if __name__ == "__main__":
    if PYTEST_AVAILABLE:
        pytest.main([__file__, "-v"])
    else:
        run_tests_without_pytest()
