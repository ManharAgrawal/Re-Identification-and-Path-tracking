"""
Unit tests for Cross-Camera Association module.
"""

import pytest
import numpy as np

# Add src to path for imports

from tracking.cross_camera import CrossCameraAssociator, GlobalIdentity, MultiCameraSystem


def test_associator_initialization():
    """Test that the associator can be initialized."""
    associator = CrossCameraAssociator()
    assert associator.similarity_threshold == 0.75
    assert associator.min_association_count == 2
    assert len(associator.global_identities) == 0


def test_create_global_identity():
    """Test creating a new global identity."""
    associator = CrossCameraAssociator()
    features = np.random.randn(2048)
    features = features / np.linalg.norm(features)
    
    global_id = associator.create_global_identity(1, 100, features, 0.9)
    assert global_id == 0
    assert len(associator.global_identities) == 1
    assert associator.get_global_id(1, 100) == 0


def test_add_track_no_match():
    """Test adding a track with no matching global identity."""
    associator = CrossCameraAssociator(similarity_threshold=0.9)
    
    # Create first identity
    features1 = np.random.randn(2048)
    features1 = features1 / np.linalg.norm(features1)
    associator.create_global_identity(1, 100, features1)
    
    # Add different track (should not match due to high threshold)
    features2 = np.random.randn(2048)
    features2 = features2 / np.linalg.norm(features2)
    global_id = associator.add_track(2, 200, features2)
    
    assert global_id is None
    assert len(associator.global_identities) == 1


def test_add_track_with_match():
    """Test adding a track that matches an existing global identity."""
    associator = CrossCameraAssociator(similarity_threshold=0.5)
    
    # Create first identity
    features1 = np.random.randn(2048)
    features1 = features1 / np.linalg.norm(features1)
    associator.create_global_identity(1, 100, features1)
    
    # Add very similar track (should match)
    features2 = features1.copy()  # Exact copy for high similarity
    global_id = associator.add_track(2, 200, features2)
    
    assert global_id == 0
    assert len(associator.global_identities) == 1


def test_same_camera_no_association():
    """Test that tracks from same camera are not associated."""
    associator = CrossCameraAssociator()
    
    features = np.random.randn(2048)
    features = features / np.linalg.norm(features)
    
    associator.create_global_identity(1, 100, features)
    global_id = associator.add_track(1, 200, features)
    
    # Should not associate (same camera)
    assert global_id is None


def test_get_camera_tracks():
    """Test getting camera tracks for a global identity."""
    associator = CrossCameraAssociator(similarity_threshold=0.5)
    
    features1 = np.random.randn(2048)
    features1 = features1 / np.linalg.norm(features1)
    associator.create_global_identity(1, 100, features1)
    
    features2 = features1.copy()  # Exact copy for high similarity
    associator.add_track(2, 200, features2)
    
    camera_tracks = associator.get_camera_tracks(0)
    assert 1 in camera_tracks
    assert 2 in camera_tracks
    assert 100 in camera_tracks[1]
    assert 200 in camera_tracks[2]


def test_get_confirmed_identities():
    """Test getting confirmed identities."""
    associator = CrossCameraAssociator(min_association_count=2)
    
    features1 = np.random.randn(2048)
    features1 = features1 / np.linalg.norm(features1)
    associator.create_global_identity(1, 100, features1)
    
    # Only one track, not confirmed
    confirmed = associator.get_confirmed_identities()
    assert len(confirmed) == 0
    
    # Add second track from different camera
    features2 = features1.copy()  # Exact copy for high similarity
    associator.add_track(2, 200, features2)
    
    # Now confirmed
    confirmed = associator.get_confirmed_identities()
    assert len(confirmed) == 1


def test_multi_camera_system():
    """Test MultiCameraSystem functionality."""
    associator = CrossCameraAssociator(similarity_threshold=0.5)
    system = MultiCameraSystem(associator)
    
    features1 = np.random.randn(2048)
    features1 = features1 / np.linalg.norm(features1)
    global_id1 = system.add_camera_track(1, 100, features1)
    
    features2 = features1.copy()  # Exact copy for high similarity
    global_id2 = system.add_camera_track(2, 200, features2)
    
    # Should be same global identity
    assert global_id1 == global_id2
    
    # Check camera tracks
    camera_tracks = associator.get_camera_tracks(global_id1)
    assert len(camera_tracks) == 2


def test_reset():
    """Test resetting the associator."""
    associator = CrossCameraAssociator()
    features = np.random.randn(2048)
    features = features / np.linalg.norm(features)
    associator.create_global_identity(1, 100, features)
    
    assert len(associator.global_identities) == 1
    
    associator.reset()
    assert len(associator.global_identities) == 0
    assert associator.next_global_id == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
