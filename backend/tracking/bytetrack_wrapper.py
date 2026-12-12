"""
ByteTrack Wrapper for Advanced Tracking

This module provides a wrapper for ByteTrack, a state-of-the-art multi-object tracker.
ByteTrack is optional and requires installation from source.

Installation instructions:
1. pip install cython bbox-associative-embedder
2. git clone https://github.com/ifzhang/ByteTrack.git
3. cd ByteTrack && python3 setup.py develop
"""

from typing import List, Tuple, Optional
import numpy as np
from dataclasses import dataclass

from tracking.detect_track import Track


@dataclass
class ByteTrackConfig:
    """Configuration for ByteTrack."""
    track_thresh: float = 0.5
    track_buffer: int = 30
    match_thresh: float = 0.8
    min_box_area: float = 10.0


class ByteTrackWrapper:
    """
    Wrapper for ByteTrack tracker.
    
    This class provides a unified interface for ByteTrack, falling back to
    SimpleTracker if ByteTrack is not installed.
    """
    
    def __init__(self, config: Optional[ByteTrackConfig] = None):
        """
        Initialize the ByteTrack wrapper.
        
        Args:
            config: Configuration for ByteTrack.
        """
        self.config = config or ByteTrackConfig()
        self.bytetrack = None
        self.next_track_id = 0
        
        try:
            from yolox.tracker.byte_tracker import BYTETracker
            self.bytetrack = BYTETracker(
                args=self._create_args()
            )
            self.use_bytetrack = True
            print("ByteTrack initialized successfully")
        except ImportError:
            print("ByteTrack not installed, falling back to SimpleTracker")
            from tracking.detect_track import SimpleTracker
            self.fallback_tracker = SimpleTracker(
                iou_threshold=self.config.match_thresh,
                max_miss_count=self.config.track_buffer,
                min_hit_count=3
            )
            self.use_bytetrack = False
    
    def _create_args(self):
        """Create args object for ByteTrack."""
        class Args:
            track_thresh = self.config.track_thresh
            track_buffer = self.config.track_buffer
            match_thresh = self.config.match_thresh
            min_box_area = self.config.min_box_area
            mot20 = False
        
        return Args()
    
    def update(
        self,
        detections: List[Tuple[int, int, int, int, float]]
    ) -> List[Track]:
        """
        Update tracks with new detections.
        
        Args:
            detections: List of (x1, y1, x2, y2, confidence) tuples.
            
        Returns:
            List of active tracks after update.
        """
        if self.use_bytetrack:
            return self._update_bytetrack(detections)
        else:
            return self._update_fallback(detections)
    
    def _update_bytetrack(self, detections: List[Tuple[int, int, int, int, float]]) -> List[Track]:
        """Update using ByteTrack."""
        # Convert detections to ByteTrack format
        dets = np.array(detections, dtype=np.float32)
        if len(dets) == 0:
            dets = np.zeros((0, 6), dtype=np.float32)
        else:
            # Add placeholder for track ID (ByteTrack expects 6 columns)
            dets = np.column_stack([dets, np.zeros(len(dets))])
        
        # Update ByteTrack
        online_targets = self.bytetrack.update(dets, [0, 0], [1920, 1080])
        
        # Convert to Track objects
        tracks = []
        for t in online_targets:
            track = Track(
                track_id=t.track_id,
                bbox=t.tlwh_to_xyah(t.tlwh),
                confidence=t.score,
                age=t.frame_id - t.start_frame,
                hit_count=t.frame_id - t.start_frame,
                miss_count=0
            )
            tracks.append(track)
        
        return tracks
    
    def _update_fallback(self, detections: List[Tuple[int, int, int, int, float]]) -> List[Track]:
        """Update using fallback SimpleTracker."""
        return self.fallback_tracker.update(detections)
    
    def reset(self):
        """Reset the tracker."""
        if self.use_bytetrack:
            self.bytetrack = None
            try:
                from yolox.tracker.byte_tracker import BYTETracker
                self.bytetrack = BYTETracker(args=self._create_args())
            except ImportError:
                pass
        else:
            self.fallback_tracker.reset()
        self.next_track_id = 0


def create_tracker(use_bytetrack: bool = True, config: Optional[ByteTrackConfig] = None):
    """
    Factory function to create a tracker.
    
    Args:
        use_bytetrack: Whether to use ByteTrack (if available).
        config: Configuration for the tracker.
        
    Returns:
        Tracker instance (ByteTrackWrapper or SimpleTracker).
    """
    if use_bytetrack:
        return ByteTrackWrapper(config)
    else:
        from tracking.detect_track import SimpleTracker
        if config:
            return SimpleTracker(
                iou_threshold=config.match_thresh,
                max_miss_count=config.track_buffer,
                min_hit_count=3
            )
        return SimpleTracker()
