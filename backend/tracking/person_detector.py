"""
Person Detection Module using YOLOv11 Nano

This module provides a clean interface for detecting people in images using YOLOv11 Nano.
It filters for person class (class 0 in COCO dataset) and applies confidence thresholds.
"""

from ultralytics import YOLO
from typing import List, Tuple, Optional
import numpy as np
import cv2


class PersonDetector:
    """
    Detects people in images using YOLOv11 Nano.
    
    YOLOv11 Nano is a lightweight object detection model that's fast and efficient.
    The COCO dataset uses class 0 for 'person'.
    """
    
    def __init__(self, model_path: str = "yolo11n.pt", confidence_threshold: float = 0.5):
        """
        Initialize the person detector.
        
        Args:
            model_path: Path to YOLOv11 Nano model weights. Downloads if not found.
            confidence_threshold: Minimum confidence score for detections (0-1).
        """
        self.model_path = model_path
        self.confidence_threshold = confidence_threshold
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the YOLO model."""
        print(f"Loading YOLO model from {self.model_path}...")
        self.model = YOLO(self.model_path)
        print("Model loaded successfully.")
    
    def detect(
        self, 
        image: np.ndarray,
        return_confidence: bool = False
    ) -> List[Tuple[int, int, int, int]]:
        """
        Detect people in a single image.
        
        Args:
            image: Input image as numpy array (BGR format from OpenCV).
            return_confidence: If True, return confidence scores along with boxes.
            
        Returns:
            List of bounding boxes as (x1, y1, x2, y2) tuples.
            If return_confidence is True, returns list of (x1, y1, x2, y2, confidence).
        """
        results = self.model(image, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Class 0 is 'person' in COCO dataset
                if int(box.cls[0]) == 0:
                    confidence = float(box.conf[0])
                    
                    # Apply confidence threshold
                    if confidence >= self.confidence_threshold:
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        
                        if return_confidence:
                            detections.append((int(x1), int(y1), int(x2), int(y2), confidence))
                        else:
                            detections.append((int(x1), int(y1), int(x2), int(y2)))
        
        return detections
    
    def detect_batch(
        self,
        images: List[np.ndarray],
        return_confidence: bool = False
    ) -> List[List[Tuple[int, int, int, int]]]:
        """
        Detect people in multiple images.
        
        Args:
            images: List of input images as numpy arrays.
            return_confidence: If True, return confidence scores along with boxes.
            
        Returns:
            List of detection lists, one per image.
        """
        all_detections = []
        for image in images:
            detections = self.detect(image, return_confidence=return_confidence)
            all_detections.append(detections)
        
        return all_detections
