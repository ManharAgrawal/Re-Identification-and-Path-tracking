"""
Unit tests for loss functions.
"""
import pytest
import torch
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from reid.losses import CrossEntropyLabelSmoothing, BatchHardTripletLoss, CombinedLoss


def test_cross_entropy_label_smoothing():
    """Test cross-entropy loss with label smoothing."""
    num_classes = 10
    loss_fn = CrossEntropyLabelSmoothing(num_classes, epsilon=0.1)
    
    logits = torch.randn(32, num_classes)
    targets = torch.randint(0, num_classes, (32,))
    
    loss = loss_fn(logits, targets)
    
    assert loss.item() > 0
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)


def test_batch_hard_triplet_loss():
    """Test batch-hard triplet loss."""
    loss_fn = BatchHardTripletLoss(margin=0.3)
    
    # Create features with some structure
    features = torch.randn(64, 128)
    targets = torch.cat([torch.zeros(32, dtype=torch.long), torch.ones(32, dtype=torch.long)])
    
    loss = loss_fn(features, targets)
    
    assert loss.item() >= 0  # Triplet loss is non-negative
    assert not torch.isnan(loss)
    assert not torch.isinf(loss)


def test_combined_loss():
    """Test combined loss."""
    num_classes = 10
    loss_fn = CombinedLoss(
        num_classes=num_classes,
        ce_weight=1.0,
        triplet_weight=1.0,
        label_smoothing=0.1,
        triplet_margin=0.3
    )
    
    logits = torch.randn(32, num_classes)
    features = torch.randn(32, 128)
    targets = torch.randint(0, num_classes, (32,))
    
    total_loss, ce_loss, triplet_loss = loss_fn(logits, features, targets)
    
    assert total_loss.item() > 0
    assert ce_loss.item() > 0
    assert triplet_loss.item() >= 0
    assert not torch.isnan(total_loss)
    assert not torch.isinf(total_loss)

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
