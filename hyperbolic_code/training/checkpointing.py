"""
Checkpoint management for hyperbolic video-text training.

Handles saving and loading of model checkpoints, including support for
resuming training from a previous run.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


class CheckpointManager:
    """
    Manages saving and loading of model checkpoints.

    Saves only trainable parameters to reduce checkpoint size.
    Supports keeping the best and latest checkpoints, plus periodic saves.

    Args:
        output_dir: Directory to save checkpoints
        keep_latest: Number of recent periodic checkpoints to keep
    """

    def __init__(self, output_dir: str, keep_latest: int = 3):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.keep_latest = keep_latest
        self._recent_checkpoints = []

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: torch.cuda.amp.GradScaler,
        global_step: int,
        epoch: int,
        metric: float,
        config: dict,
        is_best: bool = False,
    ) -> Path:
        """
        Save a checkpoint.

        Args:
            model: The model to save (only trainable params saved)
            optimizer: Optimizer state
            scheduler: Learning rate scheduler state
            scaler: AMP gradient scaler state
            global_step: Current training step
            epoch: Current epoch
            metric: Validation metric for best checkpoint tracking
            config: Training configuration
            is_best: Whether this is the best checkpoint so far

        Returns:
            Path to the saved checkpoint
        """
        checkpoint = {
            "global_step": global_step,
            "epoch": epoch,
            "metric": metric,
            "model_state_dict": self._get_trainable_state_dict(model),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "scaler_state_dict": scaler.state_dict() if scaler else None,
            "config": config,
        }

        # Save latest checkpoint (always overwritten)
        latest_path = self.output_dir / "checkpoint_latest.pth"
        torch.save(checkpoint, latest_path)

        # Save periodic checkpoint
        ckpt_path = self.output_dir / f"checkpoint_{global_step:08d}.pth"
        torch.save(checkpoint, ckpt_path)

        # Manage checkpoint history (keep only recent ones)
        self._recent_checkpoints.append(ckpt_path)
        if len(self._recent_checkpoints) > self.keep_latest:
            old_ckpt = self._recent_checkpoints.pop(0)
            if old_ckpt.exists():
                old_ckpt.unlink()

        # Update last checkpoint info
        (self.output_dir / "last_checkpoint.txt").write_text(str(ckpt_path.name))

        # Save best checkpoint if this is the best so far
        if is_best:
            best_path = self.output_dir / "checkpoint_best.pth"
            torch.save(checkpoint, best_path)

        return ckpt_path

    def load(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[torch.cuda.amp.GradScaler] = None,
        path: Optional[str] = None,
        device: str = "cpu",
    ) -> Dict[str, Any]:
        """
        Load a checkpoint.

        Args:
            model: Model to load weights into
            optimizer: Optimizer to load state into (optional)
            scheduler: Scheduler to load state into (optional)
            scaler: Scaler to load state into (optional)
            path: Path to checkpoint file (if None, loads latest)
            device: Device to load tensors to

        Returns:
            Dictionary with checkpoint metadata (epoch, step, config, etc.)
        """
        if path is None:
            # Try to find latest checkpoint
            last_ckpt_file = self.output_dir / "last_checkpoint.txt"
            if last_ckpt_file.exists():
                path = self.output_dir / last_ckpt_file.read_text().strip()
            else:
                latest_path = self.output_dir / "checkpoint_latest.pth"
                if latest_path.exists():
                    path = latest_path
                else:
                    raise FileNotFoundError(
                        f"No checkpoint found in {self.output_dir}"
                    )

        # Note: weights_only=False is required because checkpoint contains config dict
        # and optimizer state. Only load checkpoints from trusted sources.
        checkpoint = torch.load(path, map_location=device, weights_only=False)

        # Load trainable parameters into model
        self._load_trainable_state_dict(model, checkpoint["model_state_dict"])

        # Load optimizer state if provided
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Load scheduler state if provided
        if scheduler is not None and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        # Load scaler state if provided
        if scaler is not None and checkpoint.get("scaler_state_dict"):
            scaler.load_state_dict(checkpoint["scaler_state_dict"])

        return {
            "global_step": checkpoint.get("global_step", 0),
            "epoch": checkpoint.get("epoch", 0),
            "metric": checkpoint.get("metric", 0.0),
            "config": checkpoint.get("config", {}),
        }

    def _get_trainable_state_dict(self, model: nn.Module) -> dict:
        """Get state dict containing only trainable parameters."""
        return {
            name: param.data.clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def _load_trainable_state_dict(self, model: nn.Module, state_dict: dict):
        """Load trainable parameters from state dict into model."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in state_dict:
                param.data.copy_(state_dict[name])

    def get_latest_checkpoint_path(self) -> Optional[Path]:
        """Get path to the latest checkpoint if it exists."""
        latest_path = self.output_dir / "checkpoint_latest.pth"
        if latest_path.exists():
            return latest_path
        return None

    def get_best_checkpoint_path(self) -> Optional[Path]:
        """Get path to the best checkpoint if it exists."""
        best_path = self.output_dir / "checkpoint_best.pth"
        if best_path.exists():
            return best_path
        return None


def save_config(config: dict, output_dir: str):
    """Save training configuration to JSON file."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    config_path = output_path / "config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)


def load_config(output_dir: str) -> dict:
    """Load training configuration from JSON file."""
    config_path = Path(output_dir) / "config.json"
    with open(config_path) as f:
        return json.load(f)
