"""
Within-Camera Tracking Module

This module provides tracking functionality to maintain consistent track IDs
for people within a single camera view over time.

Uses YOLOv11 Nano for detection and ByteTrack for tracking.
"""

from typing import List, Tuple, Dict, Optional
import numpy as np
from dataclasses import dataclass, field
import cv2
import os
import json
from datetime import datetime
from pathlib import Path


@dataclass
class Track:
    """
    Represents a single tracked person.
    
    Attributes:
        track_id: Unique identifier for this track (within a single camera).
        bbox: Current bounding box (x1, y1, x2, y2).
        confidence: Detection confidence score.
        age: Number of frames this track has been active.
        hit_count: Number of successful detections for this track.
        miss_count: Number of consecutive missed detections.
        features: Optional feature embedding for Re-ID.
        first_frame: First frame number where this track was observed.
        last_frame: Last frame number where this track was observed.
        crop_paths: Paths to saved representative crop images.
    """
    track_id: int
    bbox: Tuple[int, int, int, int]
    confidence: float
    age: int = 0
    hit_count: int = 1
    miss_count: int = 0
    features: Optional[np.ndarray] = None
    first_frame: int = 0
    last_frame: int = 0
    crop_paths: List[str] = field(default_factory=list)


class SimpleTracker:
    """
    Simple within-camera tracker using IoU-based matching.
    
    This is a simplified tracker that matches detections to existing tracks
    based on Intersection over Union (IoU) of bounding boxes.
    For production, consider using ByteTrack or similar advanced trackers.
    """
    
    def __init__(
        self,
        iou_threshold: float = 0.5,
        max_miss_count: int = 10,
        min_hit_count: int = 3
    ):
        """
        Initialize the tracker.
        
        Args:
            iou_threshold: Minimum IoU to consider a match.
            max_miss_count: Maximum consecutive misses before deleting a track.
            min_hit_count: Minimum hits before confirming a track.
        """
        self.iou_threshold = iou_threshold
        self.max_miss_count = max_miss_count
        self.min_hit_count = min_hit_count
        
        self.tracks: List[Track] = []
        self.next_track_id = 0
    
    def compute_iou(
        self,
        bbox1: Tuple[int, int, int, int],
        bbox2: Tuple[int, int, int, int]
    ) -> float:
        """
        Compute Intersection over Union (IoU) between two bounding boxes.
        
        Args:
            bbox1: First bounding box (x1, y1, x2, y2).
            bbox2: Second bounding box (x1, y1, x2, y2).
            
        Returns:
            IoU score between 0 and 1.
        """
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Compute intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Compute union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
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
        # Increment age and miss count for all existing tracks
        for track in self.tracks:
            track.age += 1
            track.miss_count += 1
        
        # Match detections to existing tracks
        matched_detections = set()
        matched_tracks = set()
        
        # Create cost matrix (negative IoU for Hungarian algorithm)
        # For simplicity, use greedy matching here
        for det_idx, (x1, y1, x2, y2, conf) in enumerate(detections):
            best_iou = 0.0
            best_track_idx = -1
            
            for track_idx, track in enumerate(self.tracks):
                if track_idx in matched_tracks:
                    continue
                
                iou = self.compute_iou((x1, y1, x2, y2), track.bbox)
                if iou > best_iou and iou >= self.iou_threshold:
                    best_iou = iou
                    best_track_idx = track_idx
            
            if best_track_idx != -1:
                # Update matched track
                self.tracks[best_track_idx].bbox = (x1, y1, x2, y2)
                self.tracks[best_track_idx].confidence = conf
                self.tracks[best_track_idx].hit_count += 1
                self.tracks[best_track_idx].miss_count = 0
                matched_detections.add(det_idx)
                matched_tracks.add(best_track_idx)
        
        # Create new tracks for unmatched detections
        for det_idx, (x1, y1, x2, y2, conf) in enumerate(detections):
            if det_idx not in matched_detections:
                new_track = Track(
                    track_id=self.next_track_id,
                    bbox=(x1, y1, x2, y2),
                    confidence=conf
                )
                self.tracks.append(new_track)
                self.next_track_id += 1
        
        # Remove tracks with too many misses
        self.tracks = [
            track for track in self.tracks
            if track.miss_count <= self.max_miss_count
        ]
        
        # Return only confirmed tracks
        confirmed_tracks = [
            track for track in self.tracks
            if track.hit_count >= self.min_hit_count
        ]
        
        return confirmed_tracks
    
    def get_active_tracks(self) -> List[Track]:
        """Get all currently active tracks."""
        return self.tracks
    
    def reset(self):
        """Reset the tracker (clear all tracks)."""
        self.tracks = []
        self.next_track_id = 0


class VideoTracker:
    """
    High-level tracker for processing video frames.
    """
    
    def __init__(self, tracker: SimpleTracker):
        """
        Initialize the video tracker.
        
        Args:
            tracker: Instance of SimpleTracker or similar.
        """
        self.tracker = tracker
        self.frame_count = 0
        self.track_history: Dict[int, List[Tuple[int, Tuple[int, int, int, int]]]] = {}
    
    def process_frame(
        self,
        detections: List[Tuple[int, int, int, int, float]]
    ) -> List[Track]:
        """
        Process a single frame with detections.
        
        Args:
            detections: List of (x1, y1, x2, y2, confidence) tuples.
            
        Returns:
            List of active tracks for this frame.
        """
        self.frame_count += 1
        
        # Update tracker
        active_tracks = self.tracker.update(detections)
        
        # Record track history
        for track in active_tracks:
            if track.track_id not in self.track_history:
                self.track_history[track.track_id] = []
            self.track_history[track.track_id].append(
                (self.frame_count, track.bbox)
            )
        
        return active_tracks
    
    def get_track_history(self, track_id: int) -> List[Tuple[int, Tuple[int, int, int, int]]]:
        """
        Get the history of a specific track.
        
        Args:
            track_id: ID of the track.
            
        Returns:
            List of (frame_number, bbox) tuples.
        """
        return self.track_history.get(track_id, [])
    
    def reset(self):
        """Reset the tracker and history."""
        self.tracker.reset()
        self.frame_count = 0
        self.track_history = {}


class VideoProcessor:
    """
    High-level video processor for person detection and tracking.
    
    Uses YOLOv11 Nano for detection and ByteTrack for tracking.
    """
    
    def __init__(
        self,
        camera_id: int,
        output_dir: str = "output/tracks",
        detection_confidence: float = 0.5,
        frame_stride: int = 1,
        max_retained_crops: int = 10,
        min_confidence: float = 0.3,
        use_bytetrack: bool = True
    ):
        """
        Initialize the video processor.
        
        Args:
            camera_id: Camera identifier for this video.
            output_dir: Directory to save crops and metadata.
            detection_confidence: YOLO detection confidence threshold.
            frame_stride: Process every Nth frame.
            max_retained_crops: Maximum crops to keep per track.
            min_confidence: Minimum confidence for quality filtering.
            use_bytetrack: Use ByteTrack if available, otherwise SimpleTracker.
        """
        self.camera_id = camera_id
        self.output_dir = Path(output_dir)
        self.detection_confidence = detection_confidence
        self.frame_stride = frame_stride
        self.max_retained_crops = max_retained_crops
        self.min_confidence = min_confidence
        
        # Create output directories
        self.crops_dir = self.output_dir / "crops" / f"camera_{camera_id}"
        self.crops_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize detector (YOLOv11 Nano)
        try:
            from ultralytics import YOLO
            self.detector = YOLO("yolo11n.pt")
            print(f"Loaded YOLOv11 Nano detector")
        except ImportError:
            print("WARNING: ultralytics not installed, detection will not work")
            self.detector = None
        
        # Initialize tracker
        if use_bytetrack:
            try:
                from tracking.bytetrack_wrapper import create_tracker
                self.tracker = create_tracker()
                print(f"Using ByteTrack for tracking")
            except ImportError:
                print("WARNING: ByteTrack not available, falling back to SimpleTracker")
                from tracking.detect_track import SimpleTracker
                self.tracker = SimpleTracker()
        else:
            from tracking.detect_track import SimpleTracker
            self.tracker = SimpleTracker()
        
        self.frame_count = 0
        self.tracks: Dict[int, Track] = {}
        self.next_track_id = 0
        self.video_fps = 30.0  # Default, will be updated from video
    
    def process_video(
        self,
        video_path: str,
        save_metadata: bool = True
    ) -> Dict[int, Track]:
        """
        Process a video file for person detection and tracking.
        
        Args:
            video_path: Path to the video file.
            save_metadata: Whether to save track metadata to JSON.
            
        Returns:
            Dictionary of track_id -> Track objects.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video: {video_path}")
        
        # Get video properties
        self.video_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Processing video: {video_path}")
        print(f"  Resolution: {width}x{height}")
        print(f"  FPS: {self.video_fps:.2f}")
        print(f"  Total frames: {total_frames}")
        print(f"  Frame stride: {self.frame_stride}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Skip frames based on stride
            if self.frame_count % self.frame_stride != 0:
                self.frame_count += 1
                continue
            
            # Detect persons
            detections = self._detect_persons(frame)
            
            # Filter by confidence
            detections = [
                d for d in detections 
                if d[4] >= self.min_confidence
            ]
            
            # Update tracker
            active_tracks = self.tracker.update(detections)
            
            # Update tracks and save crops
            self._update_tracks(active_tracks, frame)
            
            self.frame_count += 1
            
            if self.frame_count % 100 == 0:
                print(f"Processed {self.frame_count}/{total_frames} frames")
        
        cap.release()
        print(f"Video processing complete. Total frames processed: {self.frame_count}")
        
        # Save metadata if requested
        if save_metadata:
            self._save_metadata(video_path, width, height, total_frames)
        
        return self.tracks
    
    def _detect_persons(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect persons in a frame using YOLOv11.
        
        Args:
            frame: Input frame (BGR format).
            
        Returns:
            List of (x1, y1, x2, y2, confidence) tuples.
        """
        if self.detector is None:
            return []
        
        # Run detection
        results = self.detector(frame, conf=self.detection_confidence, classes=[0])  # class 0 = person
        
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    detections.append((int(x1), int(y1), int(x2), int(y2), conf))
        
        return detections
    
    def _update_tracks(self, active_tracks: List[Track], frame: np.ndarray):
        """
        Update track information and save representative crops.
        
        Args:
            active_tracks: List of active tracks from tracker.
            frame: Current video frame.
        """
        for track in active_tracks:
            track_id = track.track_id
            
            if track_id not in self.tracks:
                # New track
                self.tracks[track_id] = Track(
                    track_id=track_id,
                    bbox=track.bbox,
                    confidence=track.confidence,
                    first_frame=self.frame_count,
                    last_frame=self.frame_count
                )
            else:
                # Update existing track
                self.tracks[track_id].bbox = track.bbox
                self.tracks[track_id].confidence = track.confidence
                self.tracks[track_id].last_frame = self.frame_count
                self.tracks[track_id].hit_count += 1
                self.tracks[track_id].miss_count = 0
            
            # Save crop if under retention limit
            if len(self.tracks[track_id].crop_paths) < self.max_retained_crops:
                crop_path = self._save_crop(frame, track.bbox, track_id)
                self.tracks[track_id].crop_paths.append(crop_path)
    
    def _save_crop(self, frame: np.ndarray, bbox: Tuple[int, int, int, int], track_id: int) -> str:
        """
        Save a crop image for a track.
        
        Args:
            frame: Current video frame.
            bbox: Bounding box (x1, y1, x2, y2).
            track_id: Track identifier.
            
        Returns:
            Path to saved crop image.
        """
        x1, y1, x2, y2 = bbox
        
        # Add padding
        padding = 10
        h, w = frame.shape[:2]
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(w, x2 + padding)
        y2 = min(h, y2 + padding)
        
        # Extract crop
        crop = frame[y1:y2, x1:x2]
        
        # Save crop
        crop_filename = f"track_{track_id}_frame_{self.frame_count}.jpg"
        crop_path = str(self.crops_dir / crop_filename)
        cv2.imwrite(crop_path, crop)
        
        return crop_path
    
    def _save_metadata(self, video_path: str, width: int, height: int, total_frames: int):
        """
        Save track metadata to JSON file.
        
        Args:
            video_path: Path to the processed video.
            width: Video width.
            height: Video height.
            total_frames: Total number of frames in video.
        """
        metadata = {
            "video_path": video_path,
            "camera_id": self.camera_id,
            "video_width": width,
            "video_height": height,
            "video_fps": self.video_fps,
            "total_frames": total_frames,
            "processed_frames": self.frame_count,
            "frame_stride": self.frame_stride,
            "detection_confidence": self.detection_confidence,
            "min_confidence": self.min_confidence,
            "max_retained_crops": self.max_retained_crops,
            "timestamp": datetime.now().isoformat(),
            "tracks": []
        }
        
        for track_id, track in self.tracks.items():
            # Calculate timestamps (frame number / fps)
            first_timestamp = track.first_frame / self.video_fps
            last_timestamp = track.last_frame / self.video_fps
            duration = last_timestamp - first_timestamp
            
            track_metadata = {
                "track_id": track_id,
                "camera_id": self.camera_id,
                "first_frame": track.first_frame,
                "last_frame": track.last_frame,
                "first_timestamp": round(first_timestamp, 3),
                "last_timestamp": round(last_timestamp, 3),
                "duration_seconds": round(duration, 3),
                "hit_count": track.hit_count,
                "crop_paths": track.crop_paths,
                "avg_confidence": track.confidence
            }
            metadata["tracks"].append(track_metadata)
        
        # Save metadata
        metadata_path = self.output_dir / f"camera_{self.camera_id}_metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Metadata saved to {metadata_path}")
    
    def reset(self):
        """Reset the processor state."""
        self.tracker.reset()
        self.frame_count = 0
        self.tracks = {}
        self.next_track_id = 0
