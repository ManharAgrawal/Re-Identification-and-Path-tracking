"""
Unit tests for Metrics module.
"""

import pytest
import numpy as np

# Add src to path for imports

from reid.evaluate import compute_cmc, compute_map, compute_rank_k_accuracy, evaluate, EvaluationResults


def test_compute_cmc():
    """Test CMC computation."""
    # Create simple similarity matrix where query 0 matches at rank 0,
    # query 1 matches at rank 1, query 2 matches at rank 2
    similarity_matrix = np.array([
        [0.9, 0.1, 0.1, 0.1],  # Query 0: correct match at rank 0 (gallery[0]=0)
        [0.1, 0.9, 0.1, 0.1],  # Query 1: correct match at rank 0 (gallery[1]=1)
        [0.1, 0.1, 0.1, 0.9],  # Query 2: correct match at rank 0 (gallery[3]=3, but query label is 2)
    ])
    query_labels = np.array([0, 1, 2])
    gallery_labels = np.array([0, 1, 2, 3])
    
    cmc, rank1 = compute_cmc(similarity_matrix, query_labels, gallery_labels, top_k=5)
    
    # Query 0 matches at rank 0, Query 1 matches at rank 0, Query 2 doesn't match gallery[3]
    assert rank1 == pytest.approx(2/3, rel=0.1)  # Only queries 0 and 1 have rank-1 match
    assert cmc[0] == pytest.approx(2/3, rel=0.1)


def test_compute_map():
    """Test mAP computation."""
    similarity_matrix = np.array([
        [0.9, 0.8, 0.7, 0.6],  # Query 0: correct match at rank 0
        [0.5, 0.9, 0.8, 0.7],  # Query 1: correct match at rank 1
    ])
    query_labels = np.array([0, 1])
    gallery_labels = np.array([0, 1, 2, 3])
    
    mAP = compute_map(similarity_matrix, query_labels, gallery_labels)
    
    assert 0 <= mAP <= 1


def test_compute_rank_k_accuracy():
    """Test rank-k accuracy computation."""
    similarity_matrix = np.array([
        [0.9, 0.8, 0.7, 0.6],
        [0.5, 0.9, 0.8, 0.7],
    ])
    query_labels = np.array([0, 1])
    gallery_labels = np.array([0, 1, 2, 3])
    
    rank5 = compute_rank_k_accuracy(similarity_matrix, query_labels, gallery_labels, k=5)
    assert rank5 == 1.0  # Both queries should match within top-5


def test_evaluation_results():
    """Test EvaluationResults class."""
    cmc_curve = np.array([0.5, 0.7, 0.8, 0.9, 0.95])
    results = EvaluationResults(
        rank1=0.5,
        rank5=0.9,
        rank10=0.95,
        mAP=0.6,
        cmc_curve=cmc_curve
    )
    
    assert results.rank1 == 0.5
    assert results.rank5 == 0.9
    assert results.mAP == 0.6
    
    # Test to_dict
    results_dict = results.to_dict()
    assert "rank1" in results_dict
    assert "mAP" in results_dict
    
    # Test __str__
    str_repr = str(results)
    assert "Rank-1" in str_repr
    assert "mAP" in str_repr


def test_evaluate():
    """Test evaluate function."""
    similarity_matrix = np.array([
        [0.9, 0.8, 0.7, 0.6],
        [0.5, 0.9, 0.8, 0.7],
    ])
    query_labels = np.array([0, 1])
    gallery_labels = np.array([0, 1, 2, 3])
    
    results = evaluate(similarity_matrix, query_labels, gallery_labels)
    
    assert isinstance(results, EvaluationResults)
    assert 0 <= results.rank1 <= 1
    assert 0 <= results.mAP <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
