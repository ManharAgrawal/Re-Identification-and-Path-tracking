"""
Unit tests for CropExtractor module.
"""

import pytest
import numpy as np
import cv2

# Add src to path for imports

from tracking.crop_extractor import CropExtractor


def test_extractor_initialization():
    """Test that the extractor can be initialized."""
    extractor = CropExtractor()
    assert extractor.min_width == 32
    assert extractor.min_height == 64
    assert extractor.max_aspect_ratio == 0.5
    assert extractor.min_aspect_ratio == 0.15


def test_extract_crop():
    """Test basic crop extraction."""
    extractor = CropExtractor()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    bbox = (10, 10, 50, 50)
    
    crop = extractor.extract_crop(image, bbox, padding=0)
    assert crop is not None
    assert crop.shape == (40, 40, 3)


def test_extract_crop_with_padding():
    """Test crop extraction with padding."""
    extractor = CropExtractor()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    bbox = (10, 10, 50, 50)
    
    crop = extractor.extract_crop(image, bbox, padding=5)
    assert crop is not None
    assert crop.shape == (50, 50, 3)


def test_extract_crop_boundary():
    """Test that padding respects image boundaries."""
    extractor = CropExtractor()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    bbox = (0, 0, 20, 20)
    
    crop = extractor.extract_crop(image, bbox, padding=10)
    assert crop is not None
    # Should not exceed image boundaries
    assert crop.shape[0] <= 100
    assert crop.shape[1] <= 100


def test_check_size():
    """Test size checking."""
    extractor = CropExtractor(min_width=32, min_height=64)
    
    # Too small
    small_crop = np.zeros((30, 30, 3), dtype=np.uint8)
    assert not extractor.check_size(small_crop)
    
    # Good size
    good_crop = np.zeros((100, 50, 3), dtype=np.uint8)
    assert extractor.check_size(good_crop)


def test_check_aspect_ratio():
    """Test aspect ratio checking."""
    extractor = CropExtractor(min_aspect_ratio=0.15, max_aspect_ratio=0.5)
    
    # Too wide
    wide_crop = np.zeros((100, 100, 3), dtype=np.uint8)
    assert not extractor.check_aspect_ratio(wide_crop)
    
    # Too narrow
    narrow_crop = np.zeros((100, 10, 3), dtype=np.uint8)
    assert not extractor.check_aspect_ratio(narrow_crop)
    
    # Good ratio
    good_crop = np.zeros((100, 30, 3), dtype=np.uint8)
    assert extractor.check_aspect_ratio(good_crop)


def test_check_blur():
    """Test blur detection."""
    extractor = CropExtractor(blur_threshold=100.0)
    
    # Sharp image (high variance)
    sharp = np.random.randint(0, 255, (100, 50), dtype=np.uint8)
    assert extractor.check_blur(sharp)
    
    # Blurry image (low variance)
    blurry = np.ones((100, 50), dtype=np.uint8) * 128
    assert not extractor.check_blur(blurry)


def test_is_good_quality():
    """Test comprehensive quality check."""
    extractor = CropExtractor()
    
    # Good quality crop
    good_crop = np.random.randint(0, 255, (100, 40, 3), dtype=np.uint8)
    is_good, reason = extractor.is_good_quality(good_crop)
    assert is_good
    assert reason == "Good quality"
    
    # Too small crop
    small_crop = np.zeros((30, 30, 3), dtype=np.uint8)
    is_good, reason = extractor.is_good_quality(small_crop)
    assert not is_good
    assert "Size too small" in reason


def test_extract_and_filter():
    """Test extract and filter combined."""
    extractor = CropExtractor()
    # Use a noisy image to pass blur check
    image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
    # Use a taller bbox to pass aspect ratio check (width/height should be 0.15-0.5)
    bbox = (20, 10, 40, 90)  # 20x80 crop, aspect ratio = 0.25
    
    crop, is_good, reason = extractor.extract_and_filter(image, bbox)
    assert crop is not None
    assert is_good


def test_extract_batch():
    """Test batch extraction."""
    extractor = CropExtractor()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    bboxes = [(10, 10, 50, 50), (20, 20, 60, 60)]
    
    results = extractor.extract_batch(image, bboxes)
    assert len(results) == 2
    assert all(crop is not None for crop, _, _ in results)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
