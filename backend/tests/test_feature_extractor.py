"""
Unit tests for ReIDModel module.
"""

import pytest
import numpy as np
import torch
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from reid.model import ReIDModel, compute_similarity, compute_similarity_matrix


def test_extractor_initialization():
    """Test that the extractor can be initialized."""
    extractor = ReIDModel(pretrained=False)
    assert extractor.feature_dim == 2048
    assert extractor.normalize == True


def test_forward_pass():
    """Test forward pass with dummy input."""
    extractor = ReIDModel(pretrained=False)
    dummy_input = torch.randn(2, 3, 256, 128)
    
    features = extractor(dummy_input)
    assert features.shape == (2, 2048)


def test_extract_single():
    """Test single image feature extraction."""
    extractor = ReIDModel(pretrained=False)
    # Create a dummy RGB image
    dummy_image = np.random.randint(0, 255, (128, 64, 3), dtype=np.uint8)
    
    features = extractor.extract_single(dummy_image)
    assert features.shape == (2048,)


def test_extract_batch():
    """Test batch feature extraction."""
    extractor = ReIDModel(pretrained=False)
    # Create dummy RGB images
    dummy_images = [
        np.random.randint(0, 255, (128, 64, 3), dtype=np.uint8)
        for _ in range(3)
    ]
    
    features = extractor.extract_batch(dummy_images)
    assert features.shape == (3, 2048)


def test_extract_batch_empty():
    """Test batch extraction with empty list."""
    extractor = ReIDModel(pretrained=False)
    features = extractor.extract_batch([])
    assert features.shape == (0,)


def test_compute_similarity_cosine():
    """Test cosine similarity computation."""
    features1 = np.random.randn(2048)
    features2 = np.random.randn(2048)
    # Normalize features for cosine similarity
    features1 = features1 / np.linalg.norm(features1)
    features2 = features2 / np.linalg.norm(features2)
    
    similarity = compute_similarity(features1, features2, metric="cosine")
    assert isinstance(similarity, float)
    # Cosine similarity should be between -1 and 1
    assert -1 <= similarity <= 1


def test_compute_similarity_euclidean():
    """Test euclidean similarity computation."""
    features1 = np.random.randn(2048)
    features2 = np.random.randn(2048)
    
    similarity = compute_similarity(features1, features2, metric="euclidean")
    assert isinstance(similarity, float)
    # Euclidean similarity should be between 0 and 1
    assert 0 <= similarity <= 1


def test_compute_similarity_matrix():
    """Test similarity matrix computation."""
    query_features = np.random.randn(5, 2048)
    gallery_features = np.random.randn(10, 2048)
    
    similarity_matrix = compute_similarity_matrix(query_features, gallery_features, metric="cosine")
    assert similarity_matrix.shape == (5, 10)


def test_model_with_classifier():
    """Test model with classifier head."""
    model = ReIDModel(num_classes=10, pretrained=False, use_classifier=True)
    dummy_input = torch.randn(4, 3, 256, 128)
    
    features, logits = model(dummy_input)
    
    assert features.shape == (4, 2048)
    assert logits.shape == (4, 10)


def test_model_stride_configuration():
    """Test model with different stride configurations."""
    # Test with last_stride=1
    model_stride1 = ReIDModel(pretrained=False, last_stride=1)
    dummy_input = torch.randn(4, 3, 256, 128)
    features = model_stride1(dummy_input)
    assert features.shape == (4, 2048)
    
    # Test with last_stride=2
    model_stride2 = ReIDModel(pretrained=False, last_stride=2)
    features = model_stride2(dummy_input)
    assert features.shape == (4, 2048)


def test_model_pretrained_handling():
    """Test that model handles missing pretrained weights gracefully."""
    # Test with pretrained=False (offline mode)
    model = ReIDModel(pretrained=False, use_classifier=False)
    dummy_input = torch.randn(4, 3, 256, 128)
    features = model(dummy_input)
    assert features.shape == (4, 2048)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
