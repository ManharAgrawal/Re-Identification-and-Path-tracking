"""
Evaluation Metrics for Person Re ID

This module provides standard evaluation metrics for person re-identification,
including Cumulative Matching Characteristics (CMC) and mean Average Precision (mAP).
Follows the official Market-1501 evaluation protocol.
"""

import numpy as np
from typing import List, Tuple, Dict, Optional
import json
import os


def compute_cmc(
    similarity_matrix: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    top_k: int = 10
) -> Tuple[np.ndarray, float]:
    """
    Compute Cumulative Matching Characteristics (CMC) curve.
    
    Args:
        similarity_matrix: Similarity matrix of shape (num_queries, num_gallery).
        query_labels: Query person IDs of shape (num_queries,).
        gallery_labels: Gallery person IDs of shape (num_gallery,).
        top_k: Maximum rank to compute CMC for.
        
    Returns:
        Tuple of (cmc_curve, rank1_accuracy) where cmc_curve is an array
        of length top_k with cumulative match rates.
    """
    num_queries, num_gallery = similarity_matrix.shape
    cmc = np.zeros(top_k)
    
    for i in range(num_queries):
        # Get query label
        query_label = query_labels[i]
        
        # Get similarities for this query
        similarities = similarity_matrix[i]
        
        # Sort gallery by similarity (descending)
        sorted_indices = np.argsort(similarities)[::-1]
        
        # Find the rank of the first correct match
        for rank in range(top_k):
            if rank >= num_gallery:
                break
            gallery_idx = sorted_indices[rank]
            if gallery_labels[gallery_idx] == query_label:
                cmc[rank:] += 1
                break
    
    # Normalize
    cmc = cmc / num_queries
    
    return cmc, cmc[0]


def compute_map(
    similarity_matrix: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray
) -> float:
    """
    Compute mean Average Precision (mAP).
    
    Args:
        similarity_matrix: Similarity matrix of shape (num_queries, num_gallery).
        query_labels: Query person IDs of shape (num_queries,).
        gallery_labels: Gallery person IDs of shape (num_gallery,).
        
    Returns:
        Mean Average Precision score.
    """
    num_queries = similarity_matrix.shape[0]
    aps = []
    
    for i in range(num_queries):
        query_label = query_labels[i]
        similarities = similarity_matrix[i]
        
        # Sort gallery by similarity (descending)
        sorted_indices = np.argsort(similarities)[::-1]
        
        # Compute precision at each position
        correct = 0
        precision_sum = 0.0
        num_correct_gallery = np.sum(gallery_labels == query_label)
        
        if num_correct_gallery == 0:
            continue
        
        for rank, gallery_idx in enumerate(sorted_indices):
            if gallery_labels[gallery_idx] == query_label:
                correct += 1
                precision = correct / (rank + 1)
                precision_sum += precision
        
        ap = precision_sum / num_correct_gallery
        aps.append(ap)
    
    if len(aps) == 0:
        return 0.0
    
    return np.mean(aps)


def compute_rank_k_accuracy(
    similarity_matrix: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    k: int = 5
) -> float:
    """
    Compute top-k accuracy.
    
    Args:
        similarity_matrix: Similarity matrix of shape (num_queries, num_gallery).
        query_labels: Query person IDs of shape (num_queries,).
        gallery_labels: Gallery person IDs of shape (num_gallery,).
        k: Top-k value.
        
    Returns:
        Top-k accuracy score.
    """
    cmc, _ = compute_cmc(similarity_matrix, query_labels, gallery_labels, top_k=k)
    return cmc[k - 1]


class EvaluationResults:
    """
    Container for evaluation results.
    """
    
    def __init__(
        self,
        rank1: float,
        rank5: float,
        rank10: float,
        mAP: float,
        cmc_curve: np.ndarray
    ):
        self.rank1 = rank1
        self.rank5 = rank5
        self.rank10 = rank10
        self.mAP = mAP
        self.cmc_curve = cmc_curve
    
    def to_dict(self) -> Dict:
        """Convert results to dictionary."""
        return {
            "rank1": float(self.rank1),
            "rank5": float(self.rank5),
            "rank10": float(self.rank10),
            "mAP": float(self.mAP),
            "cmc_curve": self.cmc_curve.tolist()
        }
    
    def __str__(self) -> str:
        """String representation of results."""
        return (
            f"Rank-1: {self.rank1:.4f}\n"
            f"Rank-5: {self.rank5:.4f}\n"
            f"Rank-10: {self.rank10:.4f}\n"
            f"mAP: {self.mAP:.4f}"
        )


def evaluate(
    similarity_matrix: np.ndarray,
    query_labels: np.ndarray,
    gallery_labels: np.ndarray,
    query_camera_ids: Optional[np.ndarray] = None,
    gallery_camera_ids: Optional[np.ndarray] = None,
    junk_gallery_indices: Optional[List[int]] = None,
    ranks: List[int] = None
) -> EvaluationResults:
    """
    Evaluate Re-ID model using standard metrics (official Market-1501 protocol).
    
    Args:
        similarity_matrix: Similarity matrix of shape (num_queries, num_gallery).
        query_labels: Query person IDs of shape (num_queries,).
        gallery_labels: Gallery person IDs of shape (num_gallery,).
        query_camera_ids: Query camera IDs of shape (num_queries,). If provided,
                        removes gallery images from same camera as query.
        gallery_camera_ids: Gallery camera IDs of shape (num_gallery,).
        junk_gallery_indices: List of gallery indices to exclude (junk images).
        ranks: List of ranks to compute CMC for (default: [1, 5, 10]).
        
    Returns:
        EvaluationResults object with all metrics.
    """
    if ranks is None:
        ranks = [1, 5, 10]
    
    max_rank = max(ranks)
    
    # Create a mask for valid gallery images (per query)
    valid_gallery_mask = np.ones(similarity_matrix.shape, dtype=bool)
    
    # Exclude junk images (same for all queries)
    if junk_gallery_indices is not None:
        valid_gallery_mask[:, junk_gallery_indices] = False
    
    # Apply same-camera removal if camera IDs are provided
    if query_camera_ids is not None and gallery_camera_ids is not None:
        for i in range(similarity_matrix.shape[0]):
            query_cam = query_camera_ids[i]
            # Mark gallery images from same camera as invalid for this query
            same_camera_mask = (gallery_camera_ids == query_cam)
            valid_gallery_mask[i] = valid_gallery_mask[i] & ~same_camera_mask
    
    # Filter similarity matrix and labels
    filtered_similarity = similarity_matrix.copy()
    filtered_gallery_labels = gallery_labels.copy()
    
    # Set invalid gallery similarities to -inf so they won't be ranked
    filtered_similarity[~valid_gallery_mask] = -np.inf
    
    # Compute CMC curve
    cmc_curve, rank1 = compute_cmc(
        filtered_similarity, query_labels, filtered_gallery_labels, top_k=max_rank
    )
    
    # Extract rank-1, rank-5, rank-10
    rank1 = cmc_curve[0]
    rank5 = cmc_curve[4] if 5 <= max_rank else 0.0
    rank10 = cmc_curve[9] if 10 <= max_rank else 0.0
    
    # Compute mAP
    mAP = compute_map(filtered_similarity, query_labels, filtered_gallery_labels)
    
    return EvaluationResults(rank1, rank5, rank10, mAP, cmc_curve)


def save_evaluation_results(
    results: EvaluationResults,
    output_path: str,
    experiment_config: Optional[Dict] = None
):
    """
    Save evaluation results to JSON file.
    
    Args:
        results: EvaluationResults object.
        output_path: Path to save JSON file.
        experiment_config: Optional experiment configuration to include.
    """
    output_data = {
        "metrics": results.to_dict(),
        "experiment_config": experiment_config
    }
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    print(f"Evaluation results saved to {output_path}")
