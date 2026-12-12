"""
Unit tests for Tracker module.
"""

import pytest
import numpy as np

# Add src to path for imports

from tracking.detect_track import SimpleTracker, Track, VideoTracker


def test_tracker_initialization():
    """Test that the tracker can be initialized."""
    tracker = SimpleTracker()
    assert tracker.iou_threshold == 0.5
    assert tracker.max_miss_count == 10
    assert tracker.min_hit_count == 3
    assert len(tracker.tracks) == 0


def test_compute_iou():
    """Test IoU computation."""
    tracker = SimpleTracker()
    
    # Perfect overlap
    bbox1 = (10, 10, 20, 20)
    bbox2 = (10, 10, 20, 20)
    iou = tracker.compute_iou(bbox1, bbox2)
    assert iou == 1.0
    
    # No overlap
    bbox1 = (10, 10, 20, 20)
    bbox2 = (30, 30, 40, 40)
    iou = tracker.compute_iou(bbox1, bbox2)
    assert iou == 0.0
    
    # Partial overlap
    bbox1 = (10, 10, 30, 30)
    bbox2 = (20, 20, 40, 40)
    iou = tracker.compute_iou(bbox1, bbox2)
    assert 0 < iou < 1


def test_update_new_detections():
    """Test updating tracker with new detections."""
    tracker = SimpleTracker(min_hit_count=1)
    detections = [(10, 10, 20, 20, 0.9)]
    
    tracks = tracker.update(detections)
    assert len(tracks) == 1
    assert tracks[0].track_id == 0
    assert tracks[0].bbox == (10, 10, 20, 20)


def test_update_matched_detections():
    """Test updating tracker with matched detections."""
    tracker = SimpleTracker(min_hit_count=1)
    
    # First frame
    detections = [(10, 10, 20, 20, 0.9)]
    tracks = tracker.update(detections)
    assert len(tracks) == 1
    
    # Second frame with slightly different bbox
    detections = [(11, 11, 21, 21, 0.9)]
    tracks = tracker.update(detections)
    assert len(tracks) == 1
    assert tracks[0].track_id == 0  # Same track ID
    assert tracks[0].hit_count == 2


def test_track_deletion():
    """Test that tracks are deleted after too many misses."""
    tracker = SimpleTracker(max_miss_count=2, min_hit_count=1)
    
    # Create a track
    detections = [(10, 10, 20, 20, 0.9)]
    tracks = tracker.update(detections)
    assert len(tracks) == 1
    
    # Miss 3 frames (max_miss_count=2, so deleted after 3 misses)
    detections = []
    tracks = tracker.update(detections)
    tracks = tracker.update(detections)
    tracks = tracker.update(detections)
    
    # Track should be deleted
    assert len(tracks) == 0


def test_min_hit_count():
    """Test that tracks need minimum hits to be confirmed."""
    tracker = SimpleTracker(min_hit_count=3)
    
    # First detection
    detections = [(10, 10, 20, 20, 0.9)]
    tracks = tracker.update(detections)
    assert len(tracks) == 0  # Not confirmed yet
    
    # Second detection
    detections = [(11, 11, 21, 21, 0.9)]
    tracks = tracker.update(detections)
    assert len(tracks) == 0  # Still not confirmed
    
    # Third detection
    detections = [(12, 12, 22, 22, 0.9)]
    tracks = tracker.update(detections)
    assert len(tracks) == 1  # Now confirmed


def test_video_tracker():
    """Test VideoTracker functionality."""
    simple_tracker = SimpleTracker(min_hit_count=1)
    video_tracker = VideoTracker(simple_tracker)
    
    # Process first frame
    detections = [(10, 10, 20, 20, 0.9)]
    tracks = video_tracker.process_frame(detections)
    assert len(tracks) == 1
    assert video_tracker.frame_count == 1
    
    # Process second frame
    detections = [(11, 11, 21, 21, 0.9)]
    tracks = video_tracker.process_frame(detections)
    assert len(tracks) == 1
    assert video_tracker.frame_count == 2
    
    # Check track history
    history = video_tracker.get_track_history(0)
    assert len(history) == 2


def test_tracker_reset():
    """Test resetting the tracker."""
    tracker = SimpleTracker(min_hit_count=1)
    detections = [(10, 10, 20, 20, 0.9)]
    tracker.update(detections)
    assert len(tracker.tracks) == 1
    
    tracker.reset()
    assert len(tracker.tracks) == 0
    assert tracker.next_track_id == 0


def test_video_tracker_reset():
    """Test resetting the video tracker."""
    simple_tracker = SimpleTracker(min_hit_count=1)
    video_tracker = VideoTracker(simple_tracker)
    
    detections = [(10, 10, 20, 20, 0.9)]
    video_tracker.process_frame(detections)
    
    video_tracker.reset()
    assert video_tracker.frame_count == 0
    assert len(video_tracker.track_history) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
