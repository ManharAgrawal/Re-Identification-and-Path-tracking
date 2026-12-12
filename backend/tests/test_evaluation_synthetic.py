"""
Unit tests for evaluation metrics using synthetic data.

These tests do not require actual model outputs or datasets.
"""

import pytest
import numpy as np
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from reid.evaluate import evaluate, compute_cmc, compute_map, save_evaluation_results


def test_compute_cmc():
    """Test CMC computation with synthetic data."""
    # Create synthetic similarity matrix (5 queries, 10 gallery)
    similarity_matrix = np.random.rand(5, 10)
    
    # Labels: queries 0,1,2 match gallery 0,1,2 respectively
    query_labels = np.array([0, 1, 2, 3, 4])
    gallery_labels = np.array([0, 1, 2, 5, 6, 7, 8, 9, 10, 11])
    
    cmc_curve, rank1 = compute_cmc(similarity_matrix, query_labels, gallery_labels, top_k=10)
    
    assert cmc_curve.shape == (10,)
    assert 0 <= rank1 <= 1
    assert all(0 <= x <= 1 for x in cmc_curve)


def test_compute_map():
    """Test mAP computation with synthetic data."""
    similarity_matrix = np.random.rand(5, 10)
    query_labels = np.array([0, 1, 2, 3, 4])
    gallery_labels = np.array([0, 1, 2, 0, 1, 2, 3, 4, 5, 6])
    
    mAP = compute_map(similarity_matrix, query_labels, gallery_labels)
    
    assert 0 <= mAP <= 1


def test_junk_filtering():
    """Test junk image filtering in evaluation."""
    # Create synthetic data
    similarity_matrix = np.random.rand(3, 10)
    query_labels = np.array([0, 1, 2])
    gallery_labels = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    
    # Mark indices 8, 9 as junk
    junk_indices = [8, 9]
    
    results = evaluate(
        similarity_matrix,
        query_labels,
        gallery_labels,
        junk_gallery_indices=junk_indices
    )
    
    # Results should be valid
    assert 0 <= results.rank1 <= 1
    assert 0 <= results.mAP <= 1


def test_same_camera_removal():
    """Test same-camera removal in evaluation."""
    # Create synthetic data
    similarity_matrix = np.random.rand(3, 10)
    query_labels = np.array([0, 1, 2])
    gallery_labels = np.array([0, 1, 2, 0, 1, 2, 3, 4, 5, 6])
    
    # Camera IDs: query 0 from camera 1, gallery 0,3 from camera 1
    query_camera_ids = np.array([1, 2, 3])
    gallery_camera_ids = np.array([1, 2, 3, 1, 2, 3, 4, 5, 6, 7])
    
    results = evaluate(
        similarity_matrix,
        query_labels,
        gallery_labels,
        query_camera_ids=query_camera_ids,
        gallery_camera_ids=gallery_camera_ids
    )
    
    # Results should be valid
    assert 0 <= results.rank1 <= 1
    assert 0 <= results.mAP <= 1


def test_same_camera_and_junk_filtering():
    """Test combined same-camera removal and junk filtering."""
    similarity_matrix = np.random.rand(3, 10)
    query_labels = np.array([0, 1, 2])
    gallery_labels = np.array([0, 1, 2, 0, 1, 2, 3, 4, 5, 6])
    
    query_camera_ids = np.array([1, 2, 3])
    gallery_camera_ids = np.array([1, 2, 3, 1, 2, 3, 4, 5, 6, 7])
    junk_indices = [8, 9]
    
    results = evaluate(
        similarity_matrix,
        query_labels,
        gallery_labels,
        query_camera_ids=query_camera_ids,
        gallery_camera_ids=gallery_camera_ids,
        junk_gallery_indices=junk_indices
    )
    
    assert 0 <= results.rank1 <= 1
    assert 0 <= results.mAP <= 1


def test_ranking_with_perfect_matches():
    """Test ranking with perfect matches (highest similarity for correct match)."""
    # Create similarity matrix where correct matches have highest similarity
    similarity_matrix = np.array([
        [0.9, 0.1, 0.1, 0.1, 0.1],  # Query 0 matches gallery 0
        [0.1, 0.9, 0.1, 0.1, 0.1],  # Query 1 matches gallery 1
        [0.1, 0.1, 0.9, 0.1, 0.1],  # Query 2 matches gallery 2
    ])
    
    query_labels = np.array([0, 1, 2])
    gallery_labels = np.array([0, 1, 2, 3, 4])
    
    results = evaluate(similarity_matrix, query_labels, gallery_labels)
    
    # Should have perfect rank-1 accuracy
    assert results.rank1 == 1.0
    assert results.rank5 == 1.0
    assert results.rank10 == 1.0


def test_save_evaluation_results():
    """Test saving evaluation results to JSON."""
    import tempfile
    import json
    
    similarity_matrix = np.random.rand(3, 5)
    query_labels = np.array([0, 1, 2])
    gallery_labels = np.array([0, 1, 2, 3, 4])
    
    results = evaluate(similarity_matrix, query_labels, gallery_labels)
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        temp_path = f.name
    
    try:
        save_evaluation_results(results, temp_path, experiment_config={"test": True})
        
        # Verify file was created and contains valid JSON
        with open(temp_path, 'r') as f:
            data = json.load(f)
        
        assert "metrics" in data
        assert "rank1" in data["metrics"]
        assert "mAP" in data["metrics"]
        assert data["experiment_config"]["test"] == True
    finally:
        os.unlink(temp_path)


def test_query_without_valid_matches():
    """Test handling of queries with no valid gallery matches."""
    similarity_matrix = np.array([
        [0.1, 0.1, 0.1],  # Query 0 has no match in gallery
        [0.9, 0.1, 0.1],  # Query 1 matches gallery 0
    ])
    
    query_labels = np.array([0, 1])
    gallery_labels = np.array([1, 2, 3])  # No match for query 0
    
    results = evaluate(similarity_matrix, query_labels, gallery_labels)
    
    # Should still compute valid metrics
    assert 0 <= results.rank1 <= 1
    assert 0 <= results.mAP <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
