#!/usr/bin/env python
"""
Zero-shot baseline evaluation for video-text retrieval.

This evaluates the frozen Qwen2-VL encoder in Euclidean space without
any hyperbolic projections or fine-tuning. This serves as the baseline
for comparison with the trained hyperbolic model.

Usage:
    python hyperbolic_code/zero_shot_baseline.py \
        --model_path /path/to/qwen2-vl \
        --anno_path /path/to/annotations.json \
        --data_root /path/to/videos \
        --output_dir ./outputs/zero_shot_baseline
"""
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from hyperbolic_code.data.hierarchical_dataset import HierarchicalVideoTextDataset
from hyperbolic_code.data.collate import hierarchical_collate_fn


def parse_args():
    parser = argparse.ArgumentParser(description="Zero-shot baseline evaluation")

    # Model
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to pretrained Qwen2-VL model")
    parser.add_argument("--architecture", type=str, default=None,
                        help="Model architecture override")

    # Data
    parser.add_argument("--anno_path", type=str, required=True,
                        help="Path to annotation JSON file")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Root directory for video files")
    parser.add_argument("--num_frames", type=int, default=32,
                        help="Number of frames to sample per video")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum samples for evaluation")

    # Evaluation
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for results")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)

    # Logging
    parser.add_argument("--wandb_project", type=str, default="hyperbolic-video-retrieval")
    parser.add_argument("--wandb_name", type=str, default=None)

    return parser.parse_args()


def compute_retrieval_metrics(
    video_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    ks: List[int] = [1, 5, 10],
) -> Dict[str, float]:
    """Compute video-to-text and text-to-video retrieval metrics."""
    # Normalize embeddings
    video_embeds = F.normalize(video_embeds, p=2, dim=-1)
    text_embeds = F.normalize(text_embeds, p=2, dim=-1)

    # Compute similarity matrix
    sim_matrix = torch.mm(video_embeds, text_embeds.t())  # [N, N]

    n_samples = sim_matrix.size(0)
    results = {}

    # Video-to-text retrieval
    v2t_ranks = []
    for i in range(n_samples):
        sim_row = sim_matrix[i]
        sorted_indices = torch.argsort(sim_row, descending=True)
        rank = (sorted_indices == i).nonzero(as_tuple=True)[0].item() + 1
        v2t_ranks.append(rank)

    v2t_ranks = torch.tensor(v2t_ranks, dtype=torch.float)
    for k in ks:
        results[f"v2t_R@{k}"] = (v2t_ranks <= k).float().mean().item() * 100

    results["v2t_MedR"] = torch.median(v2t_ranks).item()
    results["v2t_MeanR"] = v2t_ranks.float().mean().item()

    # Text-to-video retrieval
    t2v_ranks = []
    for i in range(n_samples):
        sim_col = sim_matrix[:, i]
        sorted_indices = torch.argsort(sim_col, descending=True)
        rank = (sorted_indices == i).nonzero(as_tuple=True)[0].item() + 1
        t2v_ranks.append(rank)

    t2v_ranks = torch.tensor(t2v_ranks, dtype=torch.float)
    for k in ks:
        results[f"t2v_R@{k}"] = (t2v_ranks <= k).float().mean().item() * 100

    results["t2v_MedR"] = torch.median(t2v_ranks).item()
    results["t2v_MeanR"] = t2v_ranks.float().mean().item()

    # Average metrics
    for k in ks:
        results[f"avg_R@{k}"] = (results[f"v2t_R@{k}"] + results[f"t2v_R@{k}"]) / 2

    return results


def main():
    args = parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize WandB (optional)
    try:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_name or "zero_shot_baseline",
            config=vars(args),
        )
        use_wandb = True
    except Exception as e:
        print(f"WandB initialization failed: {e}")
        use_wandb = False

    # Load encoder
    print("Loading encoder...")
    from models.modeling_encoders import AutoEncoder
    encoder = AutoEncoder.from_pretrained(
        args.model_path,
        architecture=args.architecture,
        device_map=device,
    )
    encoder.eval()

    # Create dataset
    print("Loading dataset...")
    dataset = HierarchicalVideoTextDataset(
        anno_path=args.anno_path,
        data_root=args.data_root,
        num_frames=args.num_frames,
        max_samples=args.max_samples,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=hierarchical_collate_fn,
        pin_memory=True,
    )

    print(f"Dataset size: {len(dataset)}")

    # Collect embeddings
    print("\nComputing embeddings...")
    all_video_embeds = []
    all_coarse_text_embeds = []
    all_fine_text_embeds = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Encoding"):
            # Encode video
            video_feats = encoder.encode_video(batch["video"])
            all_video_embeds.append(video_feats.cpu())

            # Encode coarse text
            coarse_feats = encoder.encode_text(batch["coarse_caption"])
            all_coarse_text_embeds.append(coarse_feats.cpu())

            # Encode fine text
            fine_feats = encoder.encode_text(batch["fine_caption"])
            all_fine_text_embeds.append(fine_feats.cpu())

    # Concatenate all embeddings
    video_embeds = torch.cat(all_video_embeds, dim=0)
    coarse_text_embeds = torch.cat(all_coarse_text_embeds, dim=0)
    fine_text_embeds = torch.cat(all_fine_text_embeds, dim=0)

    print(f"\nVideo embeddings shape: {video_embeds.shape}")
    print(f"Coarse text embeddings shape: {coarse_text_embeds.shape}")
    print(f"Fine text embeddings shape: {fine_text_embeds.shape}")

    # Compute retrieval metrics
    print("\n" + "=" * 60)
    print("ZERO-SHOT BASELINE EVALUATION (Euclidean)")
    print("=" * 60)

    results = {}

    # Video <-> Fine text retrieval (primary metric)
    print("\nVideo <-> Fine Text Retrieval:")
    print("-" * 40)
    fine_metrics = compute_retrieval_metrics(video_embeds, fine_text_embeds)
    for key, value in fine_metrics.items():
        results[f"fine_{key}"] = value
        print(f"  {key}: {value:.2f}")

    # Video <-> Coarse text retrieval
    print("\nVideo <-> Coarse Text Retrieval:")
    print("-" * 40)
    coarse_metrics = compute_retrieval_metrics(video_embeds, coarse_text_embeds)
    for key, value in coarse_metrics.items():
        results[f"coarse_{key}"] = value
        print(f"  {key}: {value:.2f}")

    # Add embedding statistics
    results["video_embed_norm_mean"] = video_embeds.norm(dim=-1).mean().item()
    results["video_embed_norm_std"] = video_embeds.norm(dim=-1).std().item()
    results["fine_text_embed_norm_mean"] = fine_text_embeds.norm(dim=-1).mean().item()
    results["fine_text_embed_norm_std"] = fine_text_embeds.norm(dim=-1).std().item()
    results["coarse_text_embed_norm_mean"] = coarse_text_embeds.norm(dim=-1).mean().item()
    results["coarse_text_embed_norm_std"] = coarse_text_embeds.norm(dim=-1).std().item()

    print("\nEmbedding Statistics:")
    print("-" * 40)
    print(f"  Video norm: {results['video_embed_norm_mean']:.4f} +/- {results['video_embed_norm_std']:.4f}")
    print(f"  Fine text norm: {results['fine_text_embed_norm_mean']:.4f} +/- {results['fine_text_embed_norm_std']:.4f}")
    print(f"  Coarse text norm: {results['coarse_text_embed_norm_mean']:.4f} +/- {results['coarse_text_embed_norm_std']:.4f}")

    # Add metadata
    results["model_path"] = args.model_path
    results["num_samples"] = len(dataset)
    results["num_frames"] = args.num_frames
    results["model_type"] = "zero_shot_euclidean"

    # Save results
    results_path = output_dir / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # Log to WandB
    if use_wandb:
        wandb.log(results)
        wandb.finish()

    print("\n" + "=" * 60)
    print("Zero-shot Baseline Evaluation Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
