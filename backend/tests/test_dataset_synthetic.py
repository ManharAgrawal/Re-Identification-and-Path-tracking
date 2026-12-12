"""
Unit tests for Market1501Dataset using synthetic filenames.

These tests do not require the actual Market-1501 dataset to be present.
"""

import pytest
import tempfile
import os
import shutil
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from reid.dataset import Market1501Dataset, inspect_dataset


def create_synthetic_dataset(root_dir, mode="train"):
    """Create a synthetic Market-1501 dataset structure for testing."""
    if mode == "train":
        data_dir = os.path.join(root_dir, "bounding_box_train")
    elif mode == "query":
        data_dir = os.path.join(root_dir, "query")
    elif mode == "gallery":
        data_dir = os.path.join(root_dir, "bounding_box_test")
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    os.makedirs(data_dir, exist_ok=True)
    
    # Create synthetic image files
    synthetic_files = []
    
    if mode == "train":
        # Training images with multiple identities and cameras
        for pid in range(1, 6):  # 5 identities
            for cid in range(1, 4):  # 3 cameras
                for i in range(3):  # 3 images per camera
                    filename = f"{pid:04d}_c{cid}s1_{i:06d}_01.jpg"
                    filepath = os.path.join(data_dir, filename)
                    # Create a minimal dummy image file
                    with open(filepath, 'wb') as f:
                        f.write(b'dummy')
                    synthetic_files.append(filename)
        
        # Add some junk images (identity -1)
        for i in range(2):
            filename = f"-1_c1s1_{i:06d}_01.jpg"
            filepath = os.path.join(data_dir, filename)
            with open(filepath, 'wb') as f:
                f.write(b'dummy')
            synthetic_files.append(filename)
    
    elif mode == "query":
        # Query images
        for pid in range(1, 4):  # 3 identities
            for cid in range(1, 3):  # 2 cameras
                filename = f"{pid:04d}_c{cid}s1_000001_01.jpg"
                filepath = os.path.join(data_dir, filename)
                with open(filepath, 'wb') as f:
                    f.write(b'dummy')
                synthetic_files.append(filename)
    
    elif mode == "gallery":
        # Gallery images
        for pid in range(1, 4):  # 3 identities
            for cid in range(1, 3):  # 2 cameras
                for i in range(2):  # 2 images per camera
                    filename = f"{pid:04d}_c{cid}s1_{i:06d}_01.jpg"
                    filepath = os.path.join(data_dir, filename)
                    with open(filepath, 'wb') as f:
                        f.write(b'dummy')
                    synthetic_files.append(filename)
        
        # Add junk images
        for i in range(1):
            filename = f"-1_c1s1_{i:06d}_01.jpg"
            filepath = os.path.join(data_dir, filename)
            with open(filepath, 'wb') as f:
                f.write(b'dummy')
            synthetic_files.append(filename)
    
    return synthetic_files


def test_dataset_parsing_with_synthetic_data():
    """Test dataset parsing with synthetic filenames."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create synthetic dataset
        files = create_synthetic_dataset(tmpdir, mode="train")
        
        # Initialize dataset
        dataset = Market1501Dataset(
            root_dir=tmpdir,
            mode="train",
            verify_counts=False,
            ignore_junk=True,
            parse_camera_id=True
        )
        
        # Check that junk images were ignored (45 valid - 2 junk = 43, but regex skips junk)
        # Actually, the regex doesn't match -1 patterns, so they're skipped entirely
        # 5 identities * 3 cameras * 3 images = 45 valid images
        assert len(dataset.image_paths) == 45
        
        # Check that we have 5 unique identities
        assert dataset.get_num_classes() == 5
        
        # Check camera IDs were parsed
        assert len(set(dataset.camera_ids)) == 3


def test_dataset_with_junk_images():
    """Test that junk images are properly handled."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create synthetic dataset with junk
        files = create_synthetic_dataset(tmpdir, mode="train")
        
        # With junk filtering enabled (junk images are skipped during regex parsing)
        dataset_with_filter = Market1501Dataset(
            root_dir=tmpdir,
            mode="train",
            verify_counts=False,
            ignore_junk=True
        )
        
        # Without junk filtering (junk images are included with -1 label)
        dataset_without_filter = Market1501Dataset(
            root_dir=tmpdir,
            mode="train",
            verify_counts=False,
            ignore_junk=False
        )
        
        # Without filter should have more images (includes junk)
        assert len(dataset_with_filter.image_paths) < len(dataset_without_filter.image_paths)


def test_dataset_query_mode():
    """Test query mode with synthetic data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        create_synthetic_dataset(tmpdir, mode="query")
        
        dataset = Market1501Dataset(
            root_dir=tmpdir,
            mode="query",
            verify_counts=False
        )
        
        assert len(dataset.image_paths) == 6  # 3 identities * 2 cameras
        assert dataset.get_num_classes() == 3


def test_dataset_gallery_mode():
    """Test gallery mode with synthetic data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        create_synthetic_dataset(tmpdir, mode="gallery")
        
        dataset = Market1501Dataset(
            root_dir=tmpdir,
            mode="gallery",
            verify_counts=False,
            ignore_junk=True
        )
        
        assert len(dataset.image_paths) == 12  # 3 identities * 2 cameras * 2 images
        assert dataset.get_num_classes() == 3


def test_dataset_inspection():
    """Test dataset inspection utility."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create synthetic dataset
        create_synthetic_dataset(tmpdir, mode="train")
        create_synthetic_dataset(tmpdir, mode="query")
        create_synthetic_dataset(tmpdir, mode="gallery")
        
        # Inspect dataset
        stats = inspect_dataset(tmpdir)
        
        # Check that statistics are correct
        assert "train" in stats
        assert "query" in stats
        assert "gallery" in stats
        assert stats["train"]["total_images"] == 47  # 45 valid + 2 junk
        assert stats["train"]["unique_identities"] == 5
        assert stats["train"]["junk_images"] == 2
        assert stats["query"]["total_images"] == 6
        assert stats["gallery"]["total_images"] == 13  # 12 valid + 1 junk


def test_dataset_invalid_mode():
    """Test that invalid mode raises error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError):
            Market1501Dataset(
                root_dir=tmpdir,
                mode="invalid_mode"
            )


def test_dataset_missing_directory():
    """Test that missing directory raises error."""
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(FileNotFoundError):
            Market1501Dataset(
                root_dir=tmpdir,
                mode="train"
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
