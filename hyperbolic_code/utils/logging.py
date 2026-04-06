"""
WandB logging utilities for hyperbolic video-text training.

Supports resuming WandB runs from checkpoints and loading configuration
from a dedicated wandb config file.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import yaml

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def load_wandb_config(config_path: Optional[str] = None) -> dict:
    """
    Load WandB configuration from a YAML file.

    Args:
        config_path: Path to wandb config file. If None, tries default locations:
            1. configs/wandb_local.yaml (user-specific, gitignored)
            2. configs/wandb.yaml (default template)

    Returns:
        Dictionary with WandB configuration
    """
    wandb_config = {}

    if config_path is None:
        # Try default locations
        base_dir = Path(__file__).parent.parent / "configs"
        candidates = [
            base_dir / "wandb_local.yaml",  # User-specific (gitignored)
            base_dir / "wandb.yaml",         # Default template
        ]
        for candidate in candidates:
            if candidate.exists():
                config_path = str(candidate)
                break

    if config_path and Path(config_path).exists():
        with open(config_path) as f:
            wandb_config = yaml.safe_load(f) or {}

    return wandb_config


def init_wandb(
    config: dict,
    output_dir: str,
    resume_from: Optional[str] = None,
    project: Optional[str] = None,
    name: Optional[str] = None,
    wandb_config_path: Optional[str] = None,
) -> Optional[object]:
    """
    Initialize WandB with optional resumption from a previous run.

    If resuming, reads the WandB run ID from a file in the output directory
    and resumes that specific run.

    Args:
        config: Training configuration dictionary
        output_dir: Output directory for checkpoints and logs
        resume_from: Path to checkpoint to resume from (triggers run resumption)
        project: WandB project name (overrides config)
        name: WandB run name (overrides config)
        wandb_config_path: Path to wandb config file (optional)

    Returns:
        WandB run object, or None if WandB is not available
    """
    if not WANDB_AVAILABLE:
        print("WandB not available. Skipping WandB initialization.")
        return None

    # Load wandb-specific configuration
    wandb_cfg = load_wandb_config(wandb_config_path)

    # Set API key from config or environment
    api_key = wandb_cfg.get("api_key") or os.environ.get("WANDB_API_KEY")
    if api_key:
        os.environ["WANDB_API_KEY"] = api_key

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wandb_id_file = output_dir / "wandb_run_id.txt"

    # Determine project and run name (priority: arg > training config > wandb config)
    wandb_project = project or config.get("wandb_project") or wandb_cfg.get("project", "hyperbolic-retrieval")
    wandb_name = name or config.get("run_name") or wandb_cfg.get("run_name")

    # Get additional wandb settings
    entity = wandb_cfg.get("entity") or None
    tags = wandb_cfg.get("tags", [])
    notes = wandb_cfg.get("notes", "")
    group = wandb_cfg.get("group")
    job_type = wandb_cfg.get("job_type", "training")
    save_code = wandb_cfg.get("save_code", True)
    mode = "offline" if wandb_cfg.get("offline", False) else "online"

    if resume_from and wandb_id_file.exists():
        # Resume existing run
        run_id = wandb_id_file.read_text().strip()
        print(f"Resuming WandB run: {run_id}")

        run = wandb.init(
            project=wandb_project,
            entity=entity,
            id=run_id,
            resume="must",
            config=config,
            mode=mode,
        )
    else:
        # Start new run
        run = wandb.init(
            project=wandb_project,
            entity=entity,
            config=config,
            name=wandb_name,
            tags=tags,
            notes=notes,
            group=group,
            job_type=job_type,
            save_code=save_code,
            mode=mode,
        )

        # Save run ID for later resumption
        wandb_id_file.write_text(run.id)
        print(f"Started new WandB run: {run.id}")

    return run


def finish_wandb():
    """Finish the current WandB run."""
    if WANDB_AVAILABLE and wandb.run is not None:
        wandb.finish()


def log_model_summary(model, input_shapes: Optional[dict] = None):
    """
    Log model architecture summary to WandB.

    Args:
        model: PyTorch model
        input_shapes: Optional dictionary of input shapes for each modality
    """
    if not WANDB_AVAILABLE:
        return

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    wandb.log({
        "model/total_params": total_params,
        "model/trainable_params": trainable_params,
        "model/frozen_params": total_params - trainable_params,
        "model/trainable_ratio": trainable_params / total_params if total_params > 0 else 0,
    })


def log_hyperbolic_params(model):
    """
    Log hyperbolic-specific parameters to WandB.

    Args:
        model: HyperbolicVideoTextModel
    """
    if not WANDB_AVAILABLE:
        return

    wandb.log({
        "hyperbolic/curvature": model.curv.exp().item(),
        "hyperbolic/logit_scale": model.logit_scale.exp().item(),
        "hyperbolic/video_alpha": model.video_alpha.exp().item(),
        "hyperbolic/coarse_text_alpha": model.coarse_text_alpha.exp().item(),
        "hyperbolic/fine_text_alpha": model.fine_text_alpha.exp().item(),
    })


def log_config_artifact(config: dict, output_dir: str):
    """
    Log configuration as a WandB artifact.

    Args:
        config: Configuration dictionary
        output_dir: Output directory
    """
    if not WANDB_AVAILABLE:
        return

    import json

    output_dir = Path(output_dir)
    config_path = output_dir / "config.json"

    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    artifact = wandb.Artifact("config", type="config")
    artifact.add_file(str(config_path))
    wandb.log_artifact(artifact)
