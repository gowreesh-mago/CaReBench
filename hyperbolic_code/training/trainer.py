"""
Training loop for hyperbolic video-text retrieval.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from .checkpointing import CheckpointManager


class HyperbolicTrainer:
    """
    Training loop for hyperbolic video-text model.

    Handles:
        - Training with mixed precision
        - WandB logging (step-wise and epoch-wise)
        - Checkpointing (best and latest)
        - Validation and early stopping

    Args:
        model: HyperbolicVideoTextModel to train
        train_dataloader: Training data loader
        val_dataloader: Validation data loader (optional)
        loss_fn: Loss function (HyperbolicVideoTextLoss)
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        config: Training configuration dictionary
        output_dir: Directory for checkpoints and logs
        device: Device to train on
        evaluator: Optional evaluator for validation metrics
    """

    def __init__(
        self,
        model: nn.Module,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader],
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        config: dict,
        output_dir: str,
        device: torch.device,
        evaluator: Optional[Any] = None,
    ):
        self.model = model
        self.train_loader = train_dataloader
        self.val_loader = val_dataloader
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.output_dir = Path(output_dir)
        self.device = device
        self.evaluator = evaluator

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Mixed precision (only enable for CUDA devices)
        self.use_amp = config.get("amp", True) and device.type == "cuda"
        self.scaler = GradScaler("cuda", enabled=self.use_amp)

        # Checkpointing
        self.checkpoint_manager = CheckpointManager(
            output_dir=str(self.output_dir),
            keep_latest=config.get("keep_checkpoints", 3),
        )

        # Training state
        self.global_step = 0
        self.current_epoch = 0
        self.best_metric = float("-inf")

        # Logging
        self.log_interval = config.get("log_interval", 10)
        self.save_interval = config.get("save_interval", 500)
        self.eval_interval = config.get("eval_interval", 1000)

        # Verbose metrics storage (saved as JSON, not WandB)
        self.verbose_metrics = {}

    def train(self, num_epochs: int):
        """
        Run training for specified number of epochs.

        Args:
            num_epochs: Number of epochs to train
        """
        for epoch in range(self.current_epoch, num_epochs):
            self.current_epoch = epoch
            epoch_loss = self._train_epoch(epoch)

            # Log epoch metrics
            self._log_epoch(epoch, epoch_loss)

            # Validation at end of epoch
            if self.val_loader is not None and self.evaluator is not None:
                val_metrics = self._validate()
                self._log_validation(val_metrics)

                # Check if best model
                metric_key = self.config.get("best_metric_key", "v2t_R@1")
                current_metric = val_metrics.get(metric_key, 0.0)
                is_best = current_metric > self.best_metric
                if is_best:
                    self.best_metric = current_metric

                # Save checkpoint
                self.checkpoint_manager.save(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    global_step=self.global_step,
                    epoch=epoch,
                    metric=current_metric,
                    config=self.config,
                    is_best=is_best,
                )

    def _train_epoch(self, epoch: int) -> float:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Average loss for the epoch
        """
        self.model.train()

        epoch_losses = []
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch}",
            leave=True,
        )

        for batch_idx, batch in enumerate(pbar):
            loss_dict = self._train_step(batch)
            epoch_losses.append(loss_dict["loss"].item())

            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss_dict['loss'].item():.4f}",
                "curv": f"{self.model.curv.exp().item():.4f}",
            })

            # Logging
            if self.global_step % self.log_interval == 0:
                self._log_step(loss_dict, epoch)

            # Periodic checkpoint
            if self.global_step % self.save_interval == 0 and self.global_step > 0:
                self.checkpoint_manager.save(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.scaler,
                    global_step=self.global_step,
                    epoch=epoch,
                    metric=self.best_metric,
                    config=self.config,
                    is_best=False,
                )

            # Periodic validation
            if (
                self.global_step % self.eval_interval == 0
                and self.global_step > 0
                and self.val_loader is not None
                and self.evaluator is not None
            ):
                val_metrics = self._validate()
                self._log_validation(val_metrics)
                self.model.train()

            self.global_step += 1

        return sum(epoch_losses) / len(epoch_losses)

    def _train_step(self, batch: dict) -> dict:
        """
        Execute one training step.

        Args:
            batch: Batch dictionary from dataloader

        Returns:
            Dictionary with loss values
        """
        self.optimizer.zero_grad()

        # Clamp model parameters
        self.model.clamp_parameters()

        with autocast(self.device.type, enabled=self.use_amp):
            # Encode video
            video_feats = self.model.encode_video(batch["video"])

            # Handle potentially empty coarse captions
            coarse_texts = [
                c if c else "" for c in batch["coarse_caption"]
            ]
            fine_texts = batch["fine_caption"]

            # Encode text
            coarse_feats = self.model.encode_coarse_text(coarse_texts)
            fine_feats = self.model.encode_fine_text(fine_texts)

            # Move masks to device
            has_coarse = batch["has_coarse"].to(self.device)
            has_fine = batch["has_fine"].to(self.device)

            # Compute loss
            loss_dict = self.loss_fn(
                video_feats=video_feats,
                coarse_feats=coarse_feats,
                fine_feats=fine_feats,
                curv=self.model.curv.exp(),
                logit_scale=self.model.logit_scale.exp(),
                has_coarse=has_coarse,
                has_fine=has_fine,
            )

            loss = loss_dict["loss"]

        # Backward pass
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        if self.scheduler is not None:
            self.scheduler.step()

        return loss_dict

    def _validate(self) -> dict:
        """
        Run validation and return metrics.

        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()

        if self.evaluator is not None:
            metrics = self.evaluator.evaluate(
                model=self.model,
                dataloader=self.val_loader,
                device=self.device,
            )
        else:
            metrics = {}

        return metrics

    def _log_step(self, loss_dict: dict, epoch: int):
        """Log step-wise metrics to WandB."""
        if not WANDB_AVAILABLE or wandb.run is None:
            return

        log_dict = {
            "epoch": epoch,
            "step": self.global_step,
            "lr": self.scheduler.get_last_lr()[0] if self.scheduler else self.config.get("learning_rate", 0),
            # Losses
            "train/loss": loss_dict["loss"].item(),
            "train/contrastive_loss": loss_dict["contrastive_loss"].item(),
            "train/entailment_coarse_fine": loss_dict["entailment_coarse_fine"].item(),
            "train/entailment_fine_video": loss_dict["entailment_fine_video"].item(),
            "train/entailment_coarse_video": loss_dict["entailment_coarse_video"].item(),
            # Violations
            "train/coarse_fine_violations": loss_dict["coarse_fine_violations"].item(),
            "train/fine_video_violations": loss_dict["fine_video_violations"].item(),
            "train/coarse_video_violations": loss_dict["coarse_video_violations"].item(),
            # Learnable parameters
            "params/curvature": self.model.curv.exp().item(),
            "params/logit_scale": loss_dict["logit_scale"],
            "params/video_alpha": self.model.video_alpha.exp().item(),
            "params/coarse_text_alpha": self.model.coarse_text_alpha.exp().item(),
            "params/fine_text_alpha": self.model.fine_text_alpha.exp().item(),
            # Angles and apertures (if available)
            "train/coarse_fine_angle_mean": loss_dict.get("coarse_fine_angle_mean", torch.tensor(0.0)).item(),
            "train/fine_video_angle_mean": loss_dict.get("fine_video_angle_mean", torch.tensor(0.0)).item(),
            "train/coarse_aperture_mean": loss_dict.get("coarse_aperture_mean", torch.tensor(0.0)).item(),
            "train/fine_aperture_mean": loss_dict.get("fine_aperture_mean", torch.tensor(0.0)).item(),
        }

        # Add distance mode metrics if available
        distance_metrics = [
            "inter_modal_dist_mean", "inter_modal_dist_pos_mean", "inter_modal_dist_neg_mean",
            "intra_video_dist_mean", "intra_text_dist_mean",
            "intra_video_dist_std", "intra_text_dist_std",
        ]
        for key in distance_metrics:
            if key in loss_dict:
                log_dict[f"train/{key}"] = loss_dict[key].item() if torch.is_tensor(loss_dict[key]) else loss_dict[key]

        wandb.log(log_dict, step=self.global_step)

    def _log_epoch(self, epoch: int, epoch_loss: float):
        """Log epoch-wise metrics."""
        if not WANDB_AVAILABLE or wandb.run is None:
            return

        wandb.log({
            "epoch": epoch,
            "train/epoch_loss": epoch_loss,
        }, step=self.global_step)

    def _log_validation(self, metrics: dict):
        """Log validation metrics to WandB."""
        if not WANDB_AVAILABLE or wandb.run is None:
            return

        log_dict = {f"val/{k}": v for k, v in metrics.items()}
        wandb.log(log_dict, step=self.global_step)

    def save_verbose_metrics(self, metrics: dict, prefix: str = "latest"):
        """
        Save verbose metrics as JSON file (not to WandB).

        Args:
            metrics: Dictionary of metrics
            prefix: Filename prefix ("latest" or "best")
        """
        filepath = self.output_dir / f"verbose_metrics_{prefix}.json"
        with open(filepath, "w") as f:
            json.dump(metrics, f, indent=2)

    def load_checkpoint(self, checkpoint_path: Optional[str] = None):
        """
        Load a checkpoint and resume training.

        Args:
            checkpoint_path: Path to checkpoint (if None, loads latest)
        """
        checkpoint_info = self.checkpoint_manager.load(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            path=checkpoint_path,
            device=str(self.device),
        )

        self.global_step = checkpoint_info["global_step"]
        self.current_epoch = checkpoint_info["epoch"]
        self.best_metric = checkpoint_info.get("metric", float("-inf"))

        print(f"Resumed from checkpoint at step {self.global_step}, epoch {self.current_epoch}")


def setup_optimizer(model: nn.Module, config: dict) -> torch.optim.Optimizer:
    """
    Setup optimizer with proper weight decay handling.

    Args:
        model: Model to optimize
        config: Configuration dictionary with learning_rate, weight_decay

    Returns:
        Configured optimizer
    """
    # Collect parameters by category
    regular_params = []
    gain_bias_params = []
    excluded_params = []

    # Parameters that should not have weight decay
    exclude_names = [
        "curv", "video_alpha", "coarse_text_alpha",
        "fine_text_alpha", "logit_scale"
    ]

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if any(ex in name for ex in exclude_names):
            excluded_params.append(param)
        elif "bias" in name or "LayerNorm" in name or "layernorm" in name.lower():
            gain_bias_params.append(param)
        else:
            regular_params.append(param)

    param_groups = [
        {"params": regular_params, "weight_decay": config.get("weight_decay", 0.2)},
        {"params": gain_bias_params, "weight_decay": 0.0},
        {"params": excluded_params, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=config.get("learning_rate", 5e-5),
        betas=(0.9, 0.98),
    )

    return optimizer


def setup_scheduler(
    optimizer: torch.optim.Optimizer,
    num_training_steps: int,
    config: dict,
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Setup learning rate scheduler with warmup.

    Args:
        optimizer: Optimizer to schedule
        num_training_steps: Total number of training steps
        config: Configuration with warmup_ratio

    Returns:
        Configured scheduler
    """
    warmup_ratio = config.get("warmup_ratio", 0.1)
    warmup_steps = int(num_training_steps * warmup_ratio)

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, warmup_steps))
        # Cosine decay
        progress = float(current_step - warmup_steps) / float(
            max(1, num_training_steps - warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159)).item()))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    return scheduler
