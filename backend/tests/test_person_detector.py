"""
Unit tests for PersonDetector module.
"""

import pytest
import numpy as np
import cv2

# Add src to path for imports

from tracking.person_detector import PersonDetector


def test_detector_initialization():
    """Test that the detector can be initialized."""
    detector = PersonDetector(confidence_threshold=0.5)
    assert detector.model is not None
    assert detector.confidence_threshold == 0.5


def test_detect_empty_image():
    """Test detection on an empty image."""
    detector = PersonDetector(confidence_threshold=0.5)
    empty_image = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = detector.detect(empty_image)
    assert isinstance(detections, list)
    # Empty image should have no detections
    assert len(detections) == 0


def test_detect_with_confidence():
    """Test detection with confidence scores."""
    detector = PersonDetector(confidence_threshold=0.5)
    empty_image = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = detector.detect(empty_image, return_confidence=True)
    assert isinstance(detections, list)


def test_detect_batch():
    """Test batch detection."""
    detector = PersonDetector(confidence_threshold=0.5)
    images = [
        np.zeros((100, 100, 3), dtype=np.uint8),
        np.zeros((100, 100, 3), dtype=np.uint8)
    ]
    all_detections = detector.detect_batch(images)
    assert len(all_detections) == 2
    assert all(isinstance(d, list) for d in all_detections)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
