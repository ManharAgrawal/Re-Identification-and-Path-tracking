"""
Loss Functions for Person Re-ID Training

This module implements loss functions for person re-identification:
- Cross-entropy loss with label smoothing
- Batch-hard triplet loss with configurable margin
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CrossEntropyLabelSmoothing(nn.Module):
    """
    Cross-entropy loss with label smoothing.
    
    Label smoothing prevents the model from being overconfident in its predictions.
    """
    
    def __init__(self, num_classes: int, epsilon: float = 0.1):
        """
        Initialize the loss.
        
        Args:
            num_classes: Number of classes.
            epsilon: Label smoothing factor (0.0 = no smoothing, 1.0 = uniform).
        """
        super(CrossEntropyLabelSmoothing, self).__init__()
        self.num_classes = num_classes
        self.epsilon = epsilon
        self.logsoftmax = nn.LogSoftmax(dim=1)
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute cross-entropy loss with label smoothing.
        
        Args:
            inputs: Logits from the model (batch_size, num_classes).
            targets: Ground truth labels (batch_size,).
            
        Returns:
            Loss value.
        """
        log_probs = self.logsoftmax(inputs)
        
        # Create smoothed labels
        targets_one_hot = torch.zeros_like(log_probs).scatter_(1, targets.unsqueeze(1), 1)
        targets_one_hot = (1 - self.epsilon) * targets_one_hot + self.epsilon / self.num_classes
        
        # Compute loss
        loss = (-targets_one_hot * log_probs).sum(dim=1).mean()
        
        return loss


class BatchHardTripletLoss(nn.Module):
    """
    Batch-hard triplet loss with configurable margin.
    
    For each anchor, selects the hardest positive and hardest negative in the batch.
    """
    
    def __init__(self, margin: float = 0.3):
        """
        Initialize the loss.
        
        Args:
            margin: Margin for triplet loss.
        """
        super(BatchHardTripletLoss, self).__init__()
        self.margin = margin
    
    def forward(self, features: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute batch-hard triplet loss.
        
        Args:
            features: Feature embeddings (batch_size, feature_dim).
            targets: Ground truth labels (batch_size,).
            
        Returns:
            Loss value.
        """
        batch_size = features.size(0)
        
        # Compute pairwise distance matrix
        dist = torch.pow(features, 2).sum(dim=1, keepdim=True).expand(batch_size, batch_size)
        dist = dist + dist.t()
        dist.addmm_(features, features.t(), beta=1, alpha=-2)
        dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
        
        # For each anchor, find the hardest positive and hardest negative
        mask = targets.expand(batch_size, batch_size).eq(targets.expand(batch_size, batch_size).t())
        
        dist_ap, dist_an = [], []
        for i in range(batch_size):
            dist_ap.append(dist[i][mask[i]].max().unsqueeze(0))
            dist_an.append(dist[i][mask[i] == 0].min().unsqueeze(0))
        
        dist_ap = torch.cat(dist_ap)
        dist_an = torch.cat(dist_an)
        
        # Compute triplet loss
        loss = F.relu(dist_ap - dist_an + self.margin).mean()
        
        return loss


class CombinedLoss(nn.Module):
    """
    Combined loss: cross-entropy with label smoothing + batch-hard triplet loss.
    """
    
    def __init__(
        self,
        num_classes: int,
        ce_weight: float = 1.0,
        triplet_weight: float = 1.0,
        label_smoothing: float = 0.1,
        triplet_margin: float = 0.3
    ):
        """
        Initialize the combined loss.
        
        Args:
            num_classes: Number of classes.
            ce_weight: Weight for cross-entropy loss.
            triplet_weight: Weight for triplet loss.
            label_smoothing: Label smoothing factor for cross-entropy.
            triplet_margin: Margin for triplet loss.
        """
        super(CombinedLoss, self).__init__()
        self.ce_weight = ce_weight
        self.triplet_weight = triplet_weight
        
        self.ce_loss = CrossEntropyLabelSmoothing(num_classes, label_smoothing)
        self.triplet_loss = BatchHardTripletLoss(triplet_margin)
    
    def forward(
        self,
        logits: torch.Tensor,
        features: torch.Tensor,
        targets: torch.Tensor
    ) -> tuple:
        """
        Compute combined loss.
        
        Args:
            logits: Classification logits (batch_size, num_classes).
            features: Feature embeddings (batch_size, feature_dim).
            targets: Ground truth labels (batch_size,).
            
        Returns:
            Tuple of (total_loss, ce_loss, triplet_loss).
        """
        ce = self.ce_loss(logits, targets)
        triplet = self.triplet_loss(features, targets)
        
        total_loss = self.ce_weight * ce + self.triplet_weight * triplet
        
        return total_loss, ce, triplet
