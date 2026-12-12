"""
Tracklet Feature Extraction Module

This module provides functionality for extracting and aggregating embeddings
from tracklets (person tracks within a single camera).
"""

from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
import os
import numpy as np
import cv2
from pathlib import Path


@dataclass
class Tracklet:
    """
    Represents a tracklet (person track within a single camera).
    
    Attributes:
        track_id: Local track ID within the camera.
        camera_id: Camera ID.
        crop_paths: Paths to saved crop images.
        first_frame: First frame number.
        last_frame: Last frame number.
        first_timestamp: First observation timestamp (seconds).
        last_timestamp: Last observation timestamp (seconds).
        embeddings: List of feature embeddings for each crop.
        aggregated_embedding: Aggregated embedding for the tracklet.
    """
    track_id: int
    camera_id: int
    crop_paths: List[str]
    first_frame: int
    last_frame: int
    first_timestamp: float
    last_timestamp: float
    embeddings: List[np.ndarray] = None
    aggregated_embedding: np.ndarray = None
    
    def __post_init__(self):
        if self.embeddings is None:
            self.embeddings = []
        if self.aggregated_embedding is None:
            self.aggregated_embedding = np.zeros(2048)


class TrackletFeatureExtractor:
    """
    Extracts and aggregates embeddings for tracklets.
    
    Aggregation method: Average pooling of all embeddings in the tracklet.
    This is a simple and effective method for Re-ID, as it captures
    the average appearance of the person across the tracklet.
    """
    
    def __init__(self, model, normalize: bool = True):
        """
        Initialize the tracklet feature extractor.
        
        Args:
            model: Re-ID model for feature extraction.
            normalize: Whether to L2-normalize embeddings.
        """
        self.model = model
        self.normalize = normalize
        self.model.eval()
    
    def extract_from_crops(
        self,
        crop_paths: List[str],
        device: str = "cpu"
    ) -> List[np.ndarray]:
        """
        Extract embeddings from a list of crop images.
        
        Args:
            crop_paths: List of paths to crop images.
            device: Device to run extraction on.
            
        Returns:
            List of feature embeddings.
        """
        images = []
        
        for crop_path in crop_paths:
            crop = cv2.imread(crop_path)
            if crop is None:
                print(f"WARNING: Could not read crop: {crop_path}")
                continue
            images.append(crop)
        
        if not images:
            return []
        
        # Extract embeddings in a single batch for efficiency
        embeddings = self.model.extract_batch(images)
        
        if self.normalize:
            embeddings = np.array([self._normalize_embedding(e) for e in embeddings])
        
        return embeddings.tolist() if isinstance(embeddings, np.ndarray) else embeddings
    
    def aggregate_embeddings(
        self,
        embeddings: List[np.ndarray],
        method: str = "average"
    ) -> np.ndarray:
        """
        Aggregate multiple embeddings into a single representation.
        
        Args:
            embeddings: List of embeddings to aggregate.
            method: Aggregation method ("average", "max", "median").
            
        Returns:
            Aggregated embedding.
        """
        if not embeddings:
            return np.zeros(2048)
        
        embeddings_array = np.array(embeddings)
        
        if method == "average":
            # Average pooling - most common for Re-ID
            aggregated = np.mean(embeddings_array, axis=0)
        elif method == "max":
            # Max pooling - captures most distinctive features
            aggregated = np.max(embeddings_array, axis=0)
        elif method == "median":
            # Median pooling - robust to outliers
            aggregated = np.median(embeddings_array, axis=0)
        else:
            raise ValueError(f"Unknown aggregation method: {method}")
        
        if self.normalize:
            aggregated = self._normalize_embedding(aggregated)
        
        return aggregated
    
    def process_tracklet(
        self,
        tracklet: Tracklet,
        device: str = "cpu",
        aggregation_method: str = "average"
    ) -> Tracklet:
        """
        Extract and aggregate embeddings for a tracklet.
        
        Args:
            tracklet: Tracklet object with crop paths.
            device: Device to run extraction on.
            aggregation_method: Method for aggregating embeddings.
            
        Returns:
            Updated tracklet with embeddings.
        """
        # Extract embeddings from crops
        embeddings = self.extract_from_crops(tracklet.crop_paths, device)
        tracklet.embeddings = embeddings
        
        # Aggregate embeddings
        if embeddings:
            tracklet.aggregated_embedding = self.aggregate_embeddings(
                embeddings, method=aggregation_method
            )
        
        return tracklet
    
    def process_tracklets(
        self,
        tracklets: List[Tracklet],
        device: str = "cpu",
        aggregation_method: str = "average"
    ) -> List[Tracklet]:
        """
        Process multiple tracklets.
        
        Args:
            tracklets: List of tracklet objects.
            device: Device to run extraction on.
            aggregation_method: Method for aggregating embeddings.
            
        Returns:
            List of updated tracklets with embeddings.
        """
        for tracklet in tracklets:
            self.process_tracklet(tracklet, device, aggregation_method)
        return tracklets
    
    @staticmethod
    def _normalize_embedding(embedding: np.ndarray) -> np.ndarray:
        """
        L2-normalize an embedding.
        
        Args:
            embedding: Feature embedding.
            
        Returns:
            Normalized embedding.
        """
        norm = np.linalg.norm(embedding)
        if norm > 0:
            return embedding / norm
        return embedding


def load_tracklets_from_metadata(
    metadata_path: str,
    crops_dir: str
) -> List[Tracklet]:
    """
    Load tracklets from tracking metadata JSON file.
    
    Args:
        metadata_path: Path to metadata JSON file.
        crops_dir: Directory containing crop images.
        
    Returns:
        List of Tracklet objects.
    """
    import json
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    tracklets = []
    
    for track_meta in metadata.get("tracks", []):
        # Resolve crop paths
        crop_paths = []
        for crop_path in track_meta.get("crop_paths", []):
            # If relative path, make it absolute
            if not os.path.isabs(crop_path):
                crop_path = os.path.join(crops_dir, os.path.basename(crop_path))
            if os.path.exists(crop_path):
                crop_paths.append(crop_path)
        
        tracklet = Tracklet(
            track_id=track_meta["track_id"],
            camera_id=track_meta["camera_id"],
            crop_paths=crop_paths,
            first_frame=track_meta["first_frame"],
            last_frame=track_meta["last_frame"],
            first_timestamp=track_meta["first_timestamp"],
            last_timestamp=track_meta["last_timestamp"]
        )
        tracklets.append(tracklet)
    
    return tracklets


def save_tracklet_embeddings(
    tracklets: List[Tracklet],
    output_path: str
):
    """
    Save tracklet embeddings to a NumPy file.
    
    Args:
        tracklets: List of tracklets with embeddings.
        output_path: Path to save embeddings.
    """
    embeddings = np.array([t.aggregated_embedding for t in tracklets])
    np.save(output_path, embeddings)
    print(f"Saved {len(tracklets)} tracklet embeddings to {output_path}")


def save_tracklet_metadata(
    tracklets: List[Tracklet],
    output_path: str
):
    """
    Save tracklet metadata to a CSV file.
    
    Args:
        tracklets: List of tracklets.
        output_path: Path to save CSV.
    """
    import csv
    
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            "track_id", "camera_id", "num_crops", 
            "first_frame", "last_frame", 
            "first_timestamp", "last_timestamp",
            "duration_seconds"
        ])
        writer.writeheader()
        
        for t in tracklets:
            writer.writerow({
                "track_id": t.track_id,
                "camera_id": t.camera_id,
                "num_crops": len(t.crop_paths),
                "first_frame": t.first_frame,
                "last_frame": t.last_frame,
                "first_timestamp": t.first_timestamp,
                "last_timestamp": t.last_timestamp,
                "duration_seconds": t.last_timestamp - t.first_timestamp
            })
    
    print(f"Saved tracklet metadata to {output_path}")
