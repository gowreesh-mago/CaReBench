#!/usr/bin/env python
"""
Evaluation script for hyperbolic video-text retrieval.

Usage:
    python hyperbolic_code/evaluate.py \
        --model_path /path/to/qwen2-vl \
        --checkpoint ./outputs/hyperbolic_run/checkpoint_best.pth \
        --anno_path /path/to/annotations.json \
        --data_root /path/to/videos \
        --output_dir ./outputs/eval
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from hyperbolic_code.models.hyperbolic_encoder import HyperbolicVideoTextModel
from hyperbolic_code.data.hierarchical_dataset import HierarchicalVideoTextDataset
from hyperbolic_code.data.collate import hierarchical_collate_fn
from hyperbolic_code.evaluation.retrieval_eval import HyperbolicRetrievalEvaluator, EuclideanRetrievalEvaluator
from hyperbolic_code.training.checkpointing import CheckpointManager
from hyperbolic_code.utils.metrics import compute_embedding_norms, compute_entailment_stats, save_verbose_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate hyperbolic video-text retrieval model")

    # Model
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to pretrained Qwen2-VL model")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to trained checkpoint")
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
                        help="Maximum samples for testing")

    # Evaluation
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for results")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)

    # Model architecture (must match training)
    parser.add_argument("--input_dim", type=int, default=3584)
    parser.add_argument("--hidden_dim", type=int, default=2048)
    parser.add_argument("--embed_dim", type=int, default=512)

    # Options
    parser.add_argument("--use_fine_text", action="store_true", default=True,
                        help="Use fine-grained text for retrieval (default)")
    parser.add_argument("--use_coarse_text", action="store_true",
                        help="Use coarse-grained text for retrieval")
    parser.add_argument("--compute_euclidean", action="store_true",
                        help="Also compute Euclidean baseline metrics")

    return parser.parse_args()


def load_data_config(args):
    """Load data configuration from data.config file or args."""
    config = vars(args).copy()

    if args.data_config and os.path.exists(args.data_config):
        data_config = {}
        with open(args.data_config) as f:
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

        if data_config:
            first_dataset = list(data_config.values())[0]
            config["anno_path"] = first_dataset.get("anno_path", args.anno_path)
            config["data_root"] = first_dataset.get("data_root", args.data_root)

    return config


def main():
    args = parse_args()
    config = load_data_config(args)

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load encoder
    print("Loading encoder...")
    from models.modeling_encoders import AutoEncoder
    encoder = AutoEncoder.from_pretrained(
        args.model_path,
        architecture=args.architecture,
        device_map=device,
    )

    # Create hyperbolic model
    print("Creating hyperbolic model...")
    model = HyperbolicVideoTextModel(
        encoder=encoder,
        input_dim=args.input_dim,
        hidden_dim=args.hidden_dim,
        embed_dim=args.embed_dim,
    )
    model = model.to(device)

    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint_manager = CheckpointManager(output_dir=str(output_dir))
    checkpoint_info = checkpoint_manager.load(
        model=model,
        path=args.checkpoint,
        device=str(device),
    )
    print(f"Loaded checkpoint from step {checkpoint_info['global_step']}, epoch {checkpoint_info['epoch']}")

    # Create dataset
    print("Loading dataset...")
    dataset = HierarchicalVideoTextDataset(
        anno_path=config["anno_path"],
        data_root=config["data_root"],
        num_frames=args.num_frames,
        max_samples=args.max_samples,
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=hierarchical_collate_fn,
        pin_memory=True,
    )

    # Create evaluators
    hyperbolic_evaluator = HyperbolicRetrievalEvaluator(ks=[1, 5, 10])
    euclidean_evaluator = EuclideanRetrievalEvaluator(ks=[1, 5, 10])

    # Run evaluation
    print("\n" + "=" * 60)
    print("Running Hyperbolic Retrieval Evaluation")
    print("=" * 60)

    use_fine = not args.use_coarse_text
    results = hyperbolic_evaluator.evaluate(
        model=model,
        dataloader=dataloader,
        device=device,
        use_fine_text=use_fine,
    )

    print("\nHyperbolic Retrieval Results:")
    print("-" * 40)
    for key, value in results.items():
        print(f"  {key}: {value:.2f}")

    # Optionally compute Euclidean baseline
    if args.compute_euclidean:
        print("\n" + "=" * 60)
        print("Running Euclidean Baseline Evaluation")
        print("=" * 60)

        euclidean_results = euclidean_evaluator.evaluate(
            model=model,
            dataloader=dataloader,
            device=device,
        )

        print("\nEuclidean Baseline Results:")
        print("-" * 40)
        for key, value in euclidean_results.items():
            print(f"  {key}: {value:.2f}")

        results.update(euclidean_results)

    # Compute detailed metrics
    print("\n" + "=" * 60)
    print("Computing Detailed Metrics")
    print("=" * 60)

    model.eval()
    with torch.no_grad():
        # Sample batch for detailed analysis
        sample_batch = next(iter(dataloader))

        video_feats = model.encode_video(sample_batch["video"])
        coarse_feats = model.encode_coarse_text(sample_batch["coarse_caption"])
        fine_feats = model.encode_fine_text(sample_batch["fine_caption"])

        # Embedding norms
        norm_stats = compute_embedding_norms(video_feats, coarse_feats, fine_feats)
        print("\nEmbedding Norms:")
        print("-" * 40)
        print(f"  Video: {norm_stats['video_norm_mean']:.4f} +/- {norm_stats['video_norm_std']:.4f}")
        print(f"  Coarse: {norm_stats['coarse_norm_mean']:.4f} +/- {norm_stats['coarse_norm_std']:.4f}")
        print(f"  Fine: {norm_stats['fine_norm_mean']:.4f} +/- {norm_stats['fine_norm_std']:.4f}")

        # Entailment statistics
        entail_stats = compute_entailment_stats(
            coarse_feats, fine_feats, video_feats, model.curv.exp()
        )
        print("\nEntailment Statistics:")
        print("-" * 40)
        print(f"  Coarse->Fine violation rate: {entail_stats['coarse_fine_violation_rate']*100:.1f}%")
        print(f"  Fine->Video violation rate: {entail_stats['fine_video_violation_rate']*100:.1f}%")
        print(f"  Coarse->Video violation rate: {entail_stats['coarse_video_violation_rate']*100:.1f}%")
        print(f"  Overall violation rate: {entail_stats['overall_violation_rate']*100:.1f}%")

        results.update(norm_stats)
        results.update(entail_stats)

    # Model parameters
    results["curvature"] = model.curv.exp().item()
    results["logit_scale"] = model.logit_scale.exp().item()
    results["video_alpha"] = model.video_alpha.exp().item()
    results["coarse_text_alpha"] = model.coarse_text_alpha.exp().item()
    results["fine_text_alpha"] = model.fine_text_alpha.exp().item()

    print("\nModel Parameters:")
    print("-" * 40)
    print(f"  Curvature: {results['curvature']:.4f}")
    print(f"  Logit Scale: {results['logit_scale']:.4f}")
    print(f"  Video Alpha: {results['video_alpha']:.6f}")
    print(f"  Coarse Text Alpha: {results['coarse_text_alpha']:.6f}")
    print(f"  Fine Text Alpha: {results['fine_text_alpha']:.6f}")

    # Save results
    results_path = output_dir / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Save verbose metrics
    save_verbose_metrics(results, output_dir, prefix="eval")

    print("\n" + "=" * 60)
    print("Evaluation Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
