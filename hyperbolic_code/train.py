#!/usr/bin/env python
"""
Main training script for hyperbolic video-text retrieval.

Usage:
    python hyperbolic_code/train.py \
        --model_path /path/to/qwen2-vl \
        --anno_path /path/to/annotations.json \
        --data_root /path/to/videos \
        --output_dir ./outputs/hyperbolic_run
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch
import yaml

# Import hyperbolic_code modules (with fallback for direct execution)
try:
    from hyperbolic_code.models.hyperbolic_encoder import HyperbolicVideoTextModel
    from hyperbolic_code.losses.combined_loss import HyperbolicVideoTextLoss
    from hyperbolic_code.data.hierarchical_dataset import HierarchicalVideoTextDataset
    from hyperbolic_code.data.collate import hierarchical_collate_fn
    from hyperbolic_code.training.trainer import HyperbolicTrainer, setup_optimizer, setup_scheduler
    from hyperbolic_code.evaluation.retrieval_eval import HyperbolicRetrievalEvaluator
    from hyperbolic_code.utils.logging import init_wandb, finish_wandb
except ImportError:
    # Fallback: add parent directory to path for direct script execution
    _parent_path = str(Path(__file__).parent.parent)
    if _parent_path not in sys.path:
        sys.path.insert(0, _parent_path)
    from hyperbolic_code.models.hyperbolic_encoder import HyperbolicVideoTextModel
    from hyperbolic_code.losses.combined_loss import HyperbolicVideoTextLoss
    from hyperbolic_code.data.hierarchical_dataset import HierarchicalVideoTextDataset
    from hyperbolic_code.data.collate import hierarchical_collate_fn
    from hyperbolic_code.training.trainer import HyperbolicTrainer, setup_optimizer, setup_scheduler
    from hyperbolic_code.evaluation.retrieval_eval import HyperbolicRetrievalEvaluator
    from hyperbolic_code.utils.logging import init_wandb, finish_wandb


def parse_args():
    parser = argparse.ArgumentParser(description="Train hyperbolic video-text retrieval model")

    # Model
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to pretrained Qwen2-VL model")
    parser.add_argument("--architecture", type=str, default=None,
                        help="Model architecture override")

    # Data
    parser.add_argument("--data_config", type=str, default=None,
                        help="Path to data config file")
    parser.add_argument("--anno_path", type=str, default=None,
                        help="Path to annotation JSON file")
    parser.add_argument("--data_root", type=str, default=None,
                        help="Root directory for video files")
    parser.add_argument("--num_frames", type=int, default=32,
                        help="Number of frames to sample per video")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum samples for testing (None for full dataset)")
    parser.add_argument("--val_anno_path", type=str, default=None,
                        help="Path to validation annotation JSON file (optional)")
    parser.add_argument("--val_data_root", type=str, default=None,
                        help="Root directory for validation video files (defaults to data_root)")

    # Training
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for checkpoints and logs")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to YAML config file")
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.2)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)

    # Model architecture
    parser.add_argument("--input_dim", type=int, default=3584,
                        help="Encoder hidden dimension")
    parser.add_argument("--hidden_dim", type=int, default=2048,
                        help="MLP hidden dimension")
    parser.add_argument("--embed_dim", type=int, default=512,
                        help="Hyperbolic embedding dimension")
    parser.add_argument("--curv_init", type=float, default=1.0,
                        help="Initial curvature value")

    # Loss weights
    parser.add_argument("--contrastive_weight", type=float, default=1.0)
    parser.add_argument("--entail_weight_cf", type=float, default=0.2,
                        help="Weight for coarse->fine entailment")
    parser.add_argument("--entail_weight_fv", type=float, default=0.2,
                        help="Weight for fine->video entailment")
    parser.add_argument("--entail_weight_cv", type=float, default=0.1,
                        help="Weight for coarse->video entailment")
    parser.add_argument("--distance_mode", type=str, default="inter",
                        choices=["inter", "intra", "both"],
                        help="Distance computation mode: inter (cross-modal), "
                             "intra (within-modal), or both")

    # Logging
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--save_interval", type=int, default=500)
    parser.add_argument("--eval_interval", type=int, default=1000)
    parser.add_argument("--wandb_project", type=str, default="hyperbolic-retrieval")
    parser.add_argument("--wandb_config", type=str, default=None,
                        help="Path to WandB config file (see configs/wandb.yaml)")
    parser.add_argument("--run_name", type=str, default=None)

    # Resume
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")

    return parser.parse_args()


def load_config(args):
    """Load config from YAML file and merge with command line args."""
    config = {}

    # Load from YAML if provided
    if args.config and os.path.exists(args.config):
        with open(args.config) as f:
            yaml_config = yaml.safe_load(f)

        # Flatten nested config
        for section, values in yaml_config.items():
            if isinstance(values, dict):
                config.update(values)
            else:
                config[section] = values

    # Override with command line args
    for key, value in vars(args).items():
        if value is not None:
            config[key] = value

    return config


def load_data_config(config):
    """Load data configuration from data.config file or args."""
    if config.get("data_config") and os.path.exists(config["data_config"]):
        # Parse data.config format
        data_config = {}
        with open(config["data_config"]) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    parts = line.split()
                    if len(parts) >= 2:
                        name = parts[0]
                        path = parts[1]
                        data_config[name] = {"anno_path": path}
                        if len(parts) >= 3:
                            data_config[name]["data_root"] = parts[2]

        # Use first dataset by default
        if data_config:
            first_dataset = list(data_config.values())[0]
            config["anno_path"] = first_dataset.get("anno_path", config.get("anno_path"))
            config["data_root"] = first_dataset.get("data_root", config.get("data_root"))

    return config


def main():
    args = parse_args()
    config = load_config(args)
    config = load_data_config(config)

    # Create output directory
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize WandB
    init_wandb(
        config=config,
        output_dir=str(output_dir),
        resume_from=config.get("resume"),
        project=config.get("wandb_project"),
        name=config.get("run_name"),
        wandb_config_path=config.get("wandb_config"),
    )

    # Load encoder from CaReBench package
    print("Loading encoder...")
    try:
        from models.modeling_encoders import AutoEncoder
    except ImportError:
        # Fallback import path
        _parent_path = str(Path(__file__).parent.parent)
        if _parent_path not in sys.path:
            sys.path.insert(0, _parent_path)
        from models.modeling_encoders import AutoEncoder
    encoder = AutoEncoder.from_pretrained(
        config["model_path"],
        architecture=config.get("architecture"),
        device_map=device,
    )

    # Create hyperbolic model
    print("Creating hyperbolic model...")
    model = HyperbolicVideoTextModel(
        encoder=encoder,
        input_dim=config.get("input_dim", 3584),
        hidden_dim=config.get("hidden_dim", 2048),
        embed_dim=config.get("embed_dim", 512),
        curv_init=config.get("curv_init", 1.0),
        learn_curv=config.get("learn_curv", True),
        dropout=config.get("dropout", 0.1),
    )
    model = model.to(device)

    # Create loss function
    loss_fn = HyperbolicVideoTextLoss(
        contrastive_weight=config.get("contrastive_weight", 1.0),
        entail_weight_coarse_fine=config.get("entail_weight_cf", 0.2),
        entail_weight_fine_video=config.get("entail_weight_fv", 0.2),
        entail_weight_coarse_video=config.get("entail_weight_cv", 0.1),
        distance_mode=config.get("distance_mode", "inter"),
    )

    # Create datasets
    print("Loading datasets...")
    train_dataset = HierarchicalVideoTextDataset(
        anno_path=config["anno_path"],
        data_root=config["data_root"],
        num_frames=config.get("num_frames", 32),
        max_samples=config.get("max_samples"),
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=config.get("batch_size", 8),
        shuffle=True,
        num_workers=config.get("num_workers", 4),
        collate_fn=hierarchical_collate_fn,
        pin_memory=True,
    )

    # Create validation loader if validation data is provided
    val_loader = None
    evaluator = None
    if config.get("val_anno_path"):
        print("Loading validation dataset...")
        val_dataset = HierarchicalVideoTextDataset(
            anno_path=config["val_anno_path"],
            data_root=config.get("val_data_root") or config["data_root"],
            num_frames=config.get("num_frames", 32),
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=config.get("batch_size", 8),
            shuffle=False,
            num_workers=config.get("num_workers", 4),
            collate_fn=hierarchical_collate_fn,
            pin_memory=True,
        )
        evaluator = HyperbolicRetrievalEvaluator()

    # Create optimizer and scheduler
    optimizer = setup_optimizer(model, config)

    num_training_steps = len(train_loader) * config.get("num_epochs", 10)
    scheduler = setup_scheduler(optimizer, num_training_steps, config)

    # Create trainer
    trainer = HyperbolicTrainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        loss_fn=loss_fn,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        output_dir=str(output_dir),
        device=device,
        evaluator=evaluator,
    )

    # Resume if specified
    if config.get("resume"):
        trainer.load_checkpoint(config["resume"])

    # Train
    print("Starting training...")
    trainer.train(num_epochs=config.get("num_epochs", 10))

    # Finish WandB
    finish_wandb()

    print("Training complete!")


if __name__ == "__main__":
    main()
