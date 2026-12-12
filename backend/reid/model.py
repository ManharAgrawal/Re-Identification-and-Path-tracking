"""
Re-ID Feature Extractor using ResNet-50

This module extracts feature embeddings from person crops using a ResNet-50 backbone
with BatchNorm neck and Global Average Pooling.
"""

import torch
import torch.nn as nn
from torchvision import models, transforms
from typing import List, Union, Optional
import numpy as np
from scipy.spatial.distance import cdist
import cv2


class ReIDModel(nn.Module):
    """
    ResNet-50 based model for person re-identification.
    
    Architecture:
    - ResNet-50 backbone (pretrained on ImageNet)
    - BatchNorm neck
    - Global Average Pooling (GAP)
    - 2048-dimensional feature embeddings
    - Optional identity classifier head
    """
    
    def __init__(
        self,
        num_classes: int = 751,
        feature_dim: int = 2048,
        pretrained: bool = True,
        normalize: bool = True,
        use_classifier: bool = False,
        last_stride: int = 1
    ):
        """
        Initialize the Re-ID model.
        
        Args:
            num_classes: Number of person identities (for classifier head).
            feature_dim: Dimension of output feature embeddings.
            pretrained: Whether to use ImageNet pre-trained weights.
            normalize: Whether to L2-normalize the output embeddings.
            use_classifier: Whether to include classification head.
            last_stride: Stride of the last convolutional layer (1 or 2).
        """
        super(ReIDModel, self).__init__()
        
        self.feature_dim = feature_dim
        self.normalize = normalize
        self.use_classifier = use_classifier
        self.last_stride = last_stride
        
        # Load pre-trained ResNet-50
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        
        # Modify the last stride if needed
        if last_stride == 1:
            # Change stride of the last conv layer from 2 to 1
            resnet.layer4[0].conv2.stride = (1, 1)
            resnet.layer4[0].downsample[0].stride = (1, 1)
        
        # Remove the final fully connected layer
        # Keep up to avgpool layer (which includes GAP)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])  # Remove fc layer
        
        # BatchNorm neck
        self.bottleneck = nn.Sequential(
            nn.BatchNorm1d(2048),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )
        
        # Global Average Pooling (already in ResNet, but ensure it's applied)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Identity classifier (optional, for training)
        if use_classifier:
            self.classifier = nn.Linear(2048, num_classes)
        else:
            self.classifier = None
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),  # Standard Re-ID image size
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet mean
                std=[0.229, 0.224, 0.225]    # ImageNet std
            )
        ])
    
    def forward(self, x: torch.Tensor) -> Union[torch.Tensor, tuple]:
        """
        Forward pass to extract features and optionally classify.
        
        Args:
            x: Input tensor of shape (batch_size, 3, 256, 128)
            
        Returns:
            Features of shape (batch_size, 2048), optionally with logits.
        """
        # Backbone
        features = self.backbone(x)  # Shape: (batch_size, 2048, 8, 4)
        
        # Global Average Pooling
        features = self.global_pool(features)  # Shape: (batch_size, 2048, 1, 1)
        features = features.flatten(1)  # Shape: (batch_size, 2048)
        
        # BatchNorm neck
        bn_features = self.bottleneck(features)  # Shape: (batch_size, 2048)
        
        # Normalize features
        if self.normalize:
            bn_features = nn.functional.normalize(bn_features, p=2, dim=1)
        
        # Classification (if enabled)
        if self.use_classifier and self.classifier is not None:
            logits = self.classifier(features)  # Use pre-BN features for classification
            return bn_features, logits
        
        return bn_features
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get only feature embeddings (no classification).
        
        Args:
            x: Input tensor of shape (batch_size, 3, 256, 128)
            
        Returns:
            Feature tensor of shape (batch_size, 2048)
        """
        return self.forward(x)
    
    def extract_single(self, image: np.ndarray) -> np.ndarray:
        """
        Extract features from a single image.
        
        Args:
            image: Input image as numpy array (BGR format from OpenCV).
            
        Returns:
            Feature embedding as numpy array of shape (2048,).
        """
        # Convert BGR to RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Preprocess
        image_tensor = self.transform(image).unsqueeze(0)  # Add batch dimension
        
        # Move to same device as model
        device = next(self.parameters()).device
        image_tensor = image_tensor.to(device)
        
        # Extract features (set to eval mode for BatchNorm)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            features = self.get_features(image_tensor)
        if was_training:
            self.train()
        
        return features.cpu().numpy()[0]
    
    def extract_batch(self, images: List[np.ndarray]) -> np.ndarray:
        """
        Extract features from multiple images.
        
        Args:
            images: List of input images as numpy arrays (BGR format).
            
        Returns:
            Feature embeddings as numpy array of shape (num_images, 2048).
        """
        if len(images) == 0:
            return np.array([])
        
        # Preprocess all images
        image_tensors = []
        for image in images:
            # Convert BGR to RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            image_tensor = self.transform(image)
            image_tensors.append(image_tensor)
        
        # Stack into batch
        batch_tensor = torch.stack(image_tensors)
        
        # Move to same device as model
        device = next(self.parameters()).device
        batch_tensor = batch_tensor.to(device)
        
        # Extract features
        with torch.no_grad():
            features = self.get_features(batch_tensor)
        
        return features.cpu().numpy()


# Backward compatibility alias
ReIDFeatureExtractor = ReIDModel


def compute_similarity(
    features1: np.ndarray,
    features2: np.ndarray,
    metric: str = "cosine"
) -> float:
    """
    Compute similarity between two feature embeddings.
    
    Args:
        features1: First feature embedding (2048-dimensional).
        features2: Second feature embedding (2048-dimensional).
        metric: Similarity metric ("cosine" or "euclidean").
        
    Returns:
        Similarity score (higher = more similar).
    """
    if metric == "cosine":
        # Cosine similarity: dot product of normalized vectors
        similarity = np.dot(features1, features2)
    elif metric == "euclidean":
        # Euclidean distance (convert to similarity)
        distance = np.linalg.norm(features1 - features2)
        similarity = 1.0 / (1.0 + distance)
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    return similarity


def compute_similarity_matrix(
    query_features: np.ndarray,
    gallery_features: np.ndarray,
    metric: str = "cosine"
) -> np.ndarray:
    """
    Compute similarity matrix between query and gallery features.
    
    Args:
        query_features: Query features of shape (num_queries, 2048).
        gallery_features: Gallery features of shape (num_gallery, 2048).
        metric: Similarity metric ("cosine" or "euclidean").
        
    Returns:
        Similarity matrix of shape (num_queries, num_gallery).
    """
    if metric == "cosine":
        # Matrix multiplication for cosine similarity (assuming L2-normalized)
        similarity_matrix = np.dot(query_features, gallery_features.T)
    elif metric == "euclidean":
        # Compute pairwise Euclidean distances
        distance_matrix = cdist(query_features, gallery_features, metric='euclidean')
        similarity_matrix = 1.0 / (1.0 + distance_matrix)
    else:
        raise ValueError(f"Unknown metric: {metric}")
    
    return similarity_matrix
