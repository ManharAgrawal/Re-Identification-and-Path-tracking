"""
Unit tests for P×K sampler.
"""

import pytest
import numpy as np
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from reid.sampler import RandomIdentitySampler


class MockDataset:
    """Mock dataset for testing sampler."""
    
    def __init__(self, data):
        self.data = data
    
    def __getitem__(self, idx):
        return self.data[idx]
    
    def __len__(self):
        return len(self.data)


def test_sampler_initialization():
    """Test that the sampler can be initialized."""
    # Create mock dataset with 20 identities, each with 10 images
    data = []
    for pid in range(20):
        for _ in range(10):
            data.append((f"image_{pid}_{_}", pid))
    
    dataset = MockDataset(data)
    
    sampler = RandomIdentitySampler(
        data_source=dataset,
        batch_size=64,  # P=16, K=4
        num_instances=4
    )
    
    assert sampler.batch_size == 64
    assert sampler.num_instances == 4
    assert sampler.num_pids_per_batch == 16
    assert len(sampler.pids) == 20


def test_sampler_batch_structure():
    """Test that sampler generates batches with correct P×K structure."""
    # Create mock dataset with 20 identities, each with 10 images
    data = []
    for pid in range(20):
        for _ in range(10):
            data.append((f"image_{pid}_{_}", pid))
    
    dataset = MockDataset(data)
    
    sampler = RandomIdentitySampler(
        data_source=dataset,
        batch_size=64,  # P=16, K=4
        num_instances=4
    )
    
    # Get first batch
    batch_indices = next(iter(sampler))
    
    assert len(batch_indices) == 64
    
    # Check that we have exactly 16 unique identities
    labels = [dataset[idx][1] for idx in batch_indices]
    unique_labels = set(labels)
    assert len(unique_labels) == 16
    
    # Check that each identity has exactly 4 images
    label_counts = {}
    for label in labels:
        label_counts[label] = label_counts.get(label, 0) + 1
    
    for count in label_counts.values():
        assert count == 4


def test_sampler_insufficient_identities():
    """Test that sampler raises error with insufficient identities."""
    # Create mock dataset with only 10 identities
    data = []
    for pid in range(10):
        for _ in range(10):
            data.append((f"image_{pid}_{_}", pid))
    
    dataset = MockDataset(data)
    
    with pytest.raises(ValueError):
        sampler = RandomIdentitySampler(
            data_source=dataset,
            batch_size=64,  # P=16, K=4
            num_instances=4
        )


def test_sampler_fewer_images_than_k():
    """Test that sampler handles identities with fewer than K images."""
    # Create mock dataset where some identities have only 2 images
    data = []
    for pid in range(20):
        num_images = 2 if pid < 5 else 10  # First 5 identities have only 2 images
        for _ in range(num_images):
            data.append((f"image_{pid}_{_}", pid))
    
    dataset = MockDataset(data)
    
    sampler = RandomIdentitySampler(
        data_source=dataset,
        batch_size=64,
        num_instances=4
    )
    
    # Should still work by sampling with replacement
    batch_indices = next(iter(sampler))
    assert len(batch_indices) == 64


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
