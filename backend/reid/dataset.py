"""
Market-1501 Dataset Loader

This module provides a PyTorch Dataset class for loading the Market-1501 dataset.
"""

import os
from typing import List, Tuple, Optional, Dict
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import re


class Market1501Dataset(Dataset):
    """
    PyTorch Dataset for Market-1501 person re-identification dataset.
    
    The Market-1501 dataset has the following naming convention:
    - Format: 0001_c1s1_001451_03.jpg
    - 0001: Person ID
    - c1: Camera ID
    - s1: Sequence ID
    - 001451: Frame number
    - 03: Detection bounding box index
    """
    
    def __init__(
        self,
        root_dir: str,
        transform: Optional[transforms.Compose] = None,
        mode: str = "train",
        verify_counts: bool = True,
        ignore_junk: bool = True,
        parse_camera_id: bool = True
    ):
        """
        Initialize the dataset.
        
        Args:
            root_dir: Root directory containing Market-1501 dataset.
            transform: Optional transform to apply to images.
            mode: "train", "query", or "gallery" mode.
            verify_counts: Whether to verify identity counts against expected values.
            ignore_junk: Whether to ignore junk images (identity -1).
            parse_camera_id: Whether to parse camera ID from filenames.
        """
        self.root_dir = root_dir
        self.transform = transform
        self.mode = mode
        self.verify_counts = verify_counts
        self.ignore_junk = ignore_junk
        self.parse_camera_id = parse_camera_id
        
        # Determine dataset folder based on mode
        if mode == "train":
            self.data_dir = os.path.join(root_dir, "bounding_box_train")
            self.expected_identities = 751
        elif mode == "query":
            self.data_dir = os.path.join(root_dir, "query")
            self.expected_identities = 750
        elif mode == "gallery":
            self.data_dir = os.path.join(root_dir, "bounding_box_test")
            self.expected_identities = 750
        else:
            raise ValueError(f"Unknown mode: {mode}. Must be 'train', 'query', or 'gallery'.")
        
        # Load image paths and labels
        self.image_paths, self.labels, self.camera_ids = self._load_data()
        
        print(f"Loaded {len(self.image_paths)} images for {mode} mode")
        print(f"Number of unique identities: {len(set(self.labels))}")
        if self.parse_camera_id:
            print(f"Number of unique cameras: {len(set(self.camera_ids))}")
        
        # Verify identity counts if requested
        if verify_counts:
            self._verify_counts()
    
    def _load_data(self) -> Tuple[List[str], List[int], List[int]]:
        """
        Load image paths and parse person IDs and camera IDs from filenames.
        
        Returns:
            Tuple of (image_paths, labels, camera_ids) where labels are person IDs.
        """
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Dataset directory not found: {self.data_dir}")
        
        image_paths = []
        labels = []
        camera_ids = []
        
        # Get all jpg files
        for filename in os.listdir(self.data_dir):
            if not filename.endswith(".jpg"):
                continue
            
            # Skip junk images (identity -1)
            if self.ignore_junk and filename.startswith("-1"):
                continue
            
            image_path = os.path.join(self.data_dir, filename)
            
            # Parse person ID and camera ID from filename
            # Format: 0001_c1s1_001451_03.jpg or 0001_c1s1_001451_03_bbox.jpg
            # Junk images: -1_c1s1_001451_03.jpg
            try:
                # Check for junk images first (identity -1)
                if filename.startswith("-1_"):
                    if self.ignore_junk:
                        continue
                    else:
                        # Still try to parse camera ID for junk images
                        match = re.match(r'-1_c(\d+)', filename)
                        if match:
                            camera_id = int(match.group(1))
                            image_paths.append(image_path)
                            labels.append(-1)  # Use -1 for junk
                            camera_ids.append(camera_id)
                        continue
                
                # Use regex to extract person ID and camera ID
                match = re.match(r'(\d+)_c(\d+)', filename)
                if match:
                    person_id = int(match.group(1))
                    camera_id = int(match.group(2))
                    
                    # Skip identity -1 (junk) - redundant but safe
                    if self.ignore_junk and person_id == -1:
                        continue
                    
                    image_paths.append(image_path)
                    labels.append(person_id)
                    camera_ids.append(camera_id)
                else:
                    print(f"WARNING: Could not parse filename: {filename}")
            except (ValueError, AttributeError) as e:
                print(f"WARNING: Invalid filename format: {filename} - {e}")
        
        # Remap person IDs to 0-indexed contiguous integers
        unique_ids = sorted(set(labels))
        id_to_idx = {pid: idx for idx, pid in enumerate(unique_ids)}
        labels = [id_to_idx[label] for label in labels]
        
        # Store original IDs for verification
        self.original_ids = unique_ids
        
        # Remap camera IDs to 0-indexed contiguous integers if parsing
        if self.parse_camera_id:
            unique_cameras = sorted(set(camera_ids))
            camera_to_idx = {cid: idx for idx, cid in enumerate(unique_cameras)}
            camera_ids = [camera_to_idx[cid] for cid in camera_ids]
        else:
            camera_ids = [0] * len(labels)
        
        return image_paths, labels, camera_ids
    
    def _verify_counts(self):
        """Verify identity counts against expected values."""
        num_identities = len(self.original_ids)
        
        if num_identities != self.expected_identities:
            print(f"WARNING: Expected {self.expected_identities} identities, found {num_identities}")
            if self.mode == "train" and num_identities != 751:
                print("WARNING: Training identity count does not match expected 751")
            elif self.mode in ["query", "gallery"] and num_identities != 750:
                print(f"WARNING: {self.mode} identity count does not match expected 750")
        else:
            print(f"Identity count verified: {num_identities} (expected {self.expected_identities})")
    
    def __len__(self) -> int:
        """Return the number of images in the dataset."""
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a single image and its label.
        
        Args:
            idx: Index of the image to retrieve.
            
        Returns:
            Tuple of (image, label) where image is a tensor and label is person ID.
        """
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(image_path).convert("RGB")
        
        # Apply transforms
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_num_classes(self) -> int:
        """Return the number of unique person IDs."""
        return len(set(self.labels))


def get_train_transforms() -> transforms.Compose:
    """
    Get data augmentation transforms for training.
    
    Includes:
    - Resize to larger size for padding
    - Random horizontal flip
    - Random padding
    - Random crop
    - Random erasing
    - ImageNet normalization
    
    Returns:
        Composed transforms for training.
    """
    return transforms.Compose([
        transforms.Resize((288, 144)),  # Larger size for padding/crop
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.Pad(10),  # Add padding
        transforms.RandomCrop((256, 128)),  # Random crop to target size
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.RandomErasing(p=0.5),  # Random erasing
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_test_transforms() -> transforms.Compose:
    """
    Get transforms for testing (no augmentation).
    
    Returns:
        Composed transforms for testing.
    """
    return transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def inspect_dataset(root_dir: str) -> Dict:
    """
    Inspect the Market-1501 dataset structure and provide statistics.
    
    Args:
        root_dir: Root directory of Market-1501 dataset.
        
    Returns:
        Dictionary with dataset statistics.
    """
    stats = {
        "root_dir": root_dir,
        "folders": {},
        "train": {},
        "query": {},
        "gallery": {}
    }
    
    # Check root directory
    if not os.path.exists(root_dir):
        stats["error"] = f"Root directory not found: {root_dir}"
        return stats
    
    # List all folders
    for item in os.listdir(root_dir):
        item_path = os.path.join(root_dir, item)
        if os.path.isdir(item_path):
            stats["folders"][item] = len(os.listdir(item_path))
    
    # Inspect training set
    train_dir = os.path.join(root_dir, "bounding_box_train")
    if os.path.exists(train_dir):
        train_files = [f for f in os.listdir(train_dir) if f.endswith(".jpg")]
        stats["train"]["total_images"] = len(train_files)
        
        # Count identities
        identities = set()
        junk_count = 0
        for f in train_files:
            if f.startswith("-1"):
                junk_count += 1
            else:
                match = re.match(r'(\d+)_c(\d+)', f)
                if match:
                    identities.add(int(match.group(1)))
        
        stats["train"]["unique_identities"] = len(identities)
        stats["train"]["junk_images"] = junk_count
    else:
        stats["train"]["error"] = "Directory not found"
    
    # Inspect query set
    query_dir = os.path.join(root_dir, "query")
    if os.path.exists(query_dir):
        query_files = [f for f in os.listdir(query_dir) if f.endswith(".jpg")]
        stats["query"]["total_images"] = len(query_files)
        
        identities = set()
        for f in query_files:
            match = re.match(r'(\d+)_c(\d+)', f)
            if match:
                identities.add(int(match.group(1)))
        
        stats["query"]["unique_identities"] = len(identities)
    else:
        stats["query"]["error"] = "Directory not found"
    
    # Inspect gallery set
    gallery_dir = os.path.join(root_dir, "bounding_box_test")
    if os.path.exists(gallery_dir):
        gallery_files = [f for f in os.listdir(gallery_dir) if f.endswith(".jpg")]
        stats["gallery"]["total_images"] = len(gallery_files)
        
        identities = set()
        junk_count = 0
        for f in gallery_files:
            if f.startswith("-1"):
                junk_count += 1
            else:
                match = re.match(r'(\d+)_c(\d+)', f)
                if match:
                    identities.add(int(match.group(1)))
        
        stats["gallery"]["unique_identities"] = len(identities)
        stats["gallery"]["junk_images"] = junk_count
    else:
        stats["gallery"]["error"] = "Directory not found"
    
    return stats
