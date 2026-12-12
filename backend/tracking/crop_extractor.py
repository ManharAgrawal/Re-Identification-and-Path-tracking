"""
Person Crop Extraction and Quality Filtering Module

This module extracts person crops from detected bounding boxes and applies quality filters
to ensure only good-quality images are used for Re-ID.
"""

from typing import List, Tuple, Optional
import numpy as np
import cv2


class CropExtractor:
    """
    Extracts and filters person crops from detected bounding boxes.
    
    Quality filters include:
    - Minimum size (width and height)
    - Aspect ratio constraints
    - Blur detection (using Laplacian variance)
    """
    
    def __init__(
        self,
        min_width: int = 32,
        min_height: int = 64,
        max_aspect_ratio: float = 0.5,
        min_aspect_ratio: float = 0.15,
        blur_threshold: float = 100.0
    ):
        """
        Initialize the crop extractor with quality thresholds.
        
        Args:
            min_width: Minimum crop width in pixels.
            min_height: Minimum crop height in pixels.
            max_aspect_ratio: Maximum width/height ratio (prevents too wide crops).
            min_aspect_ratio: Minimum width/height ratio (prevents too narrow crops).
            blur_threshold: Laplacian variance threshold (lower = more blurry).
        """
        self.min_width = min_width
        self.min_height = min_height
        self.max_aspect_ratio = max_aspect_ratio
        self.min_aspect_ratio = min_aspect_ratio
        self.blur_threshold = blur_threshold
    
    def extract_crop(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        padding: int = 10
    ) -> Optional[np.ndarray]:
        """
        Extract a single crop from the image.
        
        Args:
            image: Source image as numpy array.
            bbox: Bounding box as (x1, y1, x2, y2).
            padding: Pixels to add around the bbox (with boundary checking).
            
        Returns:
            Cropped image as numpy array, or None if extraction fails.
        """
        x1, y1, x2, y2 = bbox
        height, width = image.shape[:2]
        
        # Add padding with boundary checking
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(width, x2 + padding)
        y2 = min(height, y2 + padding)
        
        # Extract crop
        crop = image[y1:y2, x1:x2]
        
        if crop.size == 0:
            return None
        
        return crop
    
    def check_size(self, crop: np.ndarray) -> bool:
        """
        Check if crop meets minimum size requirements.
        
        Args:
            crop: Crop image as numpy array.
            
        Returns:
            True if crop meets size requirements.
        """
        height, width = crop.shape[:2]
        return width >= self.min_width and height >= self.min_height
    
    def check_aspect_ratio(self, crop: np.ndarray) -> bool:
        """
        Check if crop has acceptable aspect ratio.
        
        Args:
            crop: Crop image as numpy array.
            
        Returns:
            True if aspect ratio is within acceptable range.
        """
        height, width = crop.shape[:2]
        aspect_ratio = width / height
        return self.min_aspect_ratio <= aspect_ratio <= self.max_aspect_ratio
    
    def check_blur(self, crop: np.ndarray) -> bool:
        """
        Check if crop is too blurry using Laplacian variance.
        
        Higher variance = sharper image, lower variance = blurrier image.
        
        Args:
            crop: Crop image as numpy array (BGR or grayscale).
            
        Returns:
            True if crop is sharp enough (not too blurry).
        """
        # Convert to grayscale if needed
        if len(crop.shape) == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop
        
        # Compute Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        return laplacian_var >= self.blur_threshold
    
    def is_good_quality(self, crop: np.ndarray) -> Tuple[bool, str]:
        """
        Check if crop passes all quality filters.
        
        Args:
            crop: Crop image as numpy array.
            
        Returns:
            Tuple of (is_good, reason) where reason explains why it failed.
        """
        if not self.check_size(crop):
            return False, f"Size too small: {crop.shape[:2]}"
        
        if not self.check_aspect_ratio(crop):
            height, width = crop.shape[:2]
            return False, f"Aspect ratio out of range: {width/height:.2f}"
        
        if not self.check_blur(crop):
            return False, "Image too blurry"
        
        return True, "Good quality"
    
    def extract_and_filter(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
        padding: int = 10
    ) -> Tuple[Optional[np.ndarray], bool, str]:
        """
        Extract crop and apply all quality filters.
        
        Args:
            image: Source image as numpy array.
            bbox: Bounding box as (x1, y1, x2, y2).
            padding: Pixels to add around the bbox.
            
        Returns:
            Tuple of (crop, is_good, reason) where:
            - crop: Extracted crop (None if extraction fails)
            - is_good: True if crop passes quality filters
            - reason: Explanation if crop fails filters
        """
        crop = self.extract_crop(image, bbox, padding)
        
        if crop is None:
            return None, False, "Failed to extract crop"
        
        is_good, reason = self.is_good_quality(crop)
        
        return crop, is_good, reason
    
    def extract_batch(
        self,
        image: np.ndarray,
        bboxes: List[Tuple[int, int, int, int]],
        padding: int = 10,
        return_filtered: bool = True
    ) -> List[Tuple[np.ndarray, bool, str]]:
        """
        Extract multiple crops and apply quality filters.
        
        Args:
            image: Source image as numpy array.
            bboxes: List of bounding boxes as (x1, y1, x2, y2).
            padding: Pixels to add around each bbox.
            return_filtered: If False, return all crops regardless of quality.
            
        Returns:
            List of (crop, is_good, reason) tuples.
        """
        results = []
        for bbox in bboxes:
            crop, is_good, reason = self.extract_and_filter(image, bbox, padding)
            
            if return_filtered:
                results.append((crop, is_good, reason))
            else:
                # Return all crops, mark as good regardless
                results.append((crop, True, "Quality check skipped"))
        
        return results
