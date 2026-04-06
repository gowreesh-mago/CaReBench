"""
Hyperbolic retrieval evaluation using Lorentzian inner product.
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..models.lorentz_ops import pairwise_inner, pairwise_dist


class HyperbolicRetrievalEvaluator:
    """
    Evaluate video-text retrieval performance using hyperbolic distance.

    Computes Recall@K metrics for both video-to-text and text-to-video retrieval.

    Args:
        ks: List of K values for Recall@K computation
        use_distance: If True, use negative distance as similarity.
                     If False, use Lorentzian inner product (recommended).
    """

    def __init__(
        self,
        ks: Optional[List[int]] = None,
        use_distance: bool = False,
    ):
        self.ks = ks if ks is not None else [1, 5, 10]
        self.use_distance = use_distance

    @torch.inference_mode()
    def evaluate(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        device: torch.device,
        use_fine_text: bool = True,
    ) -> dict:
        """
        Evaluate retrieval performance.

        Args:
            model: HyperbolicVideoTextModel
            dataloader: DataLoader for evaluation data
            device: Device to run evaluation on
            use_fine_text: If True, use fine-grained text for retrieval.
                          If False, use coarse-grained text.

        Returns:
            Dictionary with R@K metrics for video-to-text and text-to-video
        """
        model.eval()

        video_feats_list = []
        text_feats_list = []
        video_ids = []
        text_ids = []

        # Build ground truth mappings
        video_to_text_gt = {}  # video_id -> set of text_ids
        text_to_video_gt = {}  # text_id -> video_id

        text_id_counter = 0

        for batch in tqdm(dataloader, desc="Encoding for eval"):
            batch_size = len(batch["idx"])

            # Encode videos
            v_feats = model.encode_video(batch["video"])
            video_feats_list.append(v_feats.cpu())

            # Encode text (fine-grained by default)
            if use_fine_text:
                captions = batch["fine_caption"]
                t_feats = model.encode_fine_text(captions)
            else:
                captions = batch["coarse_caption"]
                t_feats = model.encode_coarse_text(captions)
            text_feats_list.append(t_feats.cpu())

            # Track IDs and ground truth
            for i, idx in enumerate(batch["idx"]):
                video_ids.append(idx)
                video_to_text_gt[idx] = set()

                # Map text to video
                text_ids.append(text_id_counter)
                text_to_video_gt[text_id_counter] = idx
                video_to_text_gt[idx].add(text_id_counter)
                text_id_counter += 1

        # Concatenate all features
        video_feats = torch.cat(video_feats_list, dim=0).to(device)
        text_feats = torch.cat(text_feats_list, dim=0).to(device)

        curv = model.curv.exp()

        results = {}

        # Compute similarity scores
        if self.use_distance:
            # Use negative distance as similarity (higher = more similar)
            v2t_scores = -pairwise_dist(video_feats, text_feats, curv)
            t2v_scores = -pairwise_dist(text_feats, video_feats, curv)
        else:
            # Use Lorentzian inner product (higher = more similar)
            v2t_scores = pairwise_inner(video_feats, text_feats, curv)
            t2v_scores = pairwise_inner(text_feats, video_feats, curv)

        # Video-to-text retrieval
        for k in self.ks:
            recall = self._compute_recall_v2t(
                v2t_scores, video_ids, text_ids, video_to_text_gt, k
            )
            results[f"v2t_R@{k}"] = recall

        # Text-to-video retrieval
        for k in self.ks:
            recall = self._compute_recall_t2v(
                t2v_scores, text_ids, video_ids, text_to_video_gt, k
            )
            results[f"t2v_R@{k}"] = recall

        # Compute mean metrics
        results["v2t_mean"] = sum(results[f"v2t_R@{k}"] for k in self.ks) / len(self.ks)
        results["t2v_mean"] = sum(results[f"t2v_R@{k}"] for k in self.ks) / len(self.ks)
        results["mean"] = (results["v2t_mean"] + results["t2v_mean"]) / 2

        return results

    def _compute_recall_v2t(
        self,
        scores: torch.Tensor,
        query_ids: List[int],
        gallery_ids: List[int],
        gt: dict,
        k: int,
    ) -> float:
        """
        Compute Recall@K for video-to-text retrieval.

        Args:
            scores: Similarity scores, shape (num_videos, num_texts)
            query_ids: List of video IDs
            gallery_ids: List of text IDs
            gt: Ground truth mapping video_id -> set of text_ids
            k: K value for Recall@K

        Returns:
            Recall@K value (percentage)
        """
        # Get top-k indices for each query
        topk_indices = scores.argsort(dim=1, descending=True)[:, :k]

        correct = 0
        for i, qid in enumerate(query_ids):
            retrieved = set(gallery_ids[j] for j in topk_indices[i].tolist())
            if retrieved & gt[qid]:  # Check intersection
                correct += 1

        return 100.0 * correct / len(query_ids)

    def _compute_recall_t2v(
        self,
        scores: torch.Tensor,
        query_ids: List[int],
        gallery_ids: List[int],
        gt: dict,
        k: int,
    ) -> float:
        """
        Compute Recall@K for text-to-video retrieval.

        Args:
            scores: Similarity scores, shape (num_texts, num_videos)
            query_ids: List of text IDs
            gallery_ids: List of video IDs
            gt: Ground truth mapping text_id -> video_id
            k: K value for Recall@K

        Returns:
            Recall@K value (percentage)
        """
        # Get top-k indices for each query
        topk_indices = scores.argsort(dim=1, descending=True)[:, :k]

        correct = 0
        for i, qid in enumerate(query_ids):
            retrieved = [gallery_ids[j] for j in topk_indices[i].tolist()]
            if gt[qid] in retrieved:
                correct += 1

        return 100.0 * correct / len(query_ids)


class EuclideanRetrievalEvaluator:
    """
    Baseline evaluator using cosine similarity (for comparison).
    """

    def __init__(self, ks: Optional[List[int]] = None):
        self.ks = ks if ks is not None else [1, 5, 10]

    @torch.inference_mode()
    def evaluate(
        self,
        model: nn.Module,
        dataloader: DataLoader,
        device: torch.device,
    ) -> dict:
        """
        Evaluate using cosine similarity instead of hyperbolic distance.
        Uses fine-grained text without projection to hyperbolic space.
        """
        model.eval()

        video_feats_list = []
        text_feats_list = []

        for batch in tqdm(dataloader, desc="Encoding (Euclidean)"):
            # Encode without projection
            v_feats = model.encode_video(batch["video"], project=False)
            t_feats = model.encode_fine_text(batch["fine_caption"], project=False)

            # L2 normalize
            v_feats = torch.nn.functional.normalize(v_feats, dim=-1)
            t_feats = torch.nn.functional.normalize(t_feats, dim=-1)

            video_feats_list.append(v_feats.cpu())
            text_feats_list.append(t_feats.cpu())

        video_feats = torch.cat(video_feats_list, dim=0).to(device)
        text_feats = torch.cat(text_feats_list, dim=0).to(device)

        # Cosine similarity
        scores = video_feats @ text_feats.T

        results = {}
        n = scores.shape[0]

        # V2T
        for k in self.ks:
            topk = scores.argsort(dim=1, descending=True)[:, :k]
            correct = sum(1 for i in range(n) if i in topk[i].tolist())
            results[f"euclidean_v2t_R@{k}"] = 100.0 * correct / n

        # T2V
        scores_t = scores.T
        for k in self.ks:
            topk = scores_t.argsort(dim=1, descending=True)[:, :k]
            correct = sum(1 for i in range(n) if i in topk[i].tolist())
            results[f"euclidean_t2v_R@{k}"] = 100.0 * correct / n

        return results
