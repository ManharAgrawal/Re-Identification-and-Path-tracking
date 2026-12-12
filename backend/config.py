"""
Configuration file for Person Re-Identification and Path Tracking System.

This module contains all configurable hyperparameters for training, evaluation,
and tracking components.
"""

import os
from dataclasses import dataclass
from typing import Optional

@dataclass
class DataConfig:
    """Data configuration."""
    dataset_root: str = "kaggle_dataset/market-1501/Market-1501-v15.09.15"
    train_dir: str = "bounding_box_train"
    query_dir: str = "query"
    gallery_dir: str = "bounding_box_test"
    num_train_identities: int = 751
    num_test_identities: int = 750
    verify_counts: bool = True
    ignore_junk: bool = True  # Ignore junk images (identity -1)
    parse_camera_id: bool = True  # Parse camera ID from filenames


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    backbone: str = "resnet50"
    pretrained: bool = True
    feature_dim: int = 2048
    input_height: int = 256
    input_width: int = 128
    normalize_features: bool = True
    use_classifier: bool = True
    dropout: float = 0.5
    last_stride: int = 1  # Final stride of backbone (1 for no downsampling)


@dataclass
class TrainingConfig:
    """Training configuration."""
    batch_size: int = 64
    num_epochs: int = 120
    learning_rate: float = 0.00035
    weight_decay: float = 5e-4
    num_warmup_epochs: int = 10
    lr_scheduler: str = "cosine"  # Options: "cosine", "step", "plateau"
    lr_decay_rate: float = 0.1
    lr_decay_epochs: list = None  # For step scheduler
    seed: int = 42
    num_workers: int = 4
    pin_memory: bool = True
    device: str = "auto"  # Options: "auto", "cuda", "cpu"
    use_amp: bool = True  # Use mixed precision training if available
    
    # P×K sampler configuration
    p_identities: int = 16
    k_instances: int = 4
    
    # Loss configuration
    ce_weight: float = 1.0
    triplet_weight: float = 1.0
    label_smoothing: float = 0.1
    triplet_margin: float = 0.3
    
    # Checkpointing
    checkpoint_interval: int = 10
    save_best_only: bool = True
    
    def __post_init__(self):
        if self.lr_decay_epochs is None:
            self.lr_decay_epochs = [60, 100]


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    batch_size: int = 128
    num_workers: int = 4
    pin_memory: bool = True
    ranks: list = None  # Ranks to compute CMC for
    
    def __post_init__(self):
        if self.ranks is None:
            self.ranks = [1, 5, 10, 20]


@dataclass
class DetectionConfig:
    """Person detection configuration."""
    model_path: str = "yolo11n.pt"
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.45
    max_detections: int = 100
    video_frame_stride: int = 1  # Process every Nth frame

    # Bbox quality gates applied before a crop is passed to the Re-ID model.
    # Values are fractions of the source image dimensions.
    min_bbox_height_frac: float = 0.02   # Reject boxes shorter than 2% of image height
    min_bbox_width_frac: float = 0.005   # Reject boxes narrower than 0.5% of image width
    min_bbox_area_frac: float = 0.001    # Reject boxes smaller than 0.1% of image area
    require_full_body: bool = True       # Reject boxes clipped by the image edge
    edge_margin_frac: float = 0.005      # Fraction of image dim treated as "touching edge"
    dedup_iou: float = 0.7               # Merge duplicate person boxes above this IoU (0 disables)


@dataclass
class TrackingConfig:
    """Tracking configuration."""
    max_miss_count: int = 2
    min_hit_count: int = 3
    iou_threshold: float = 0.3
    similarity_threshold: float = 0.7
    max_retained_crops_per_track: int = 10  # Maximum crops to keep per track


@dataclass
class PathConfig:
    """Path reconstruction configuration."""
    min_duration_seconds: float = 1.0
    min_camera_count: int = 2
    max_gap_seconds: float = 300.0  # 5 minutes


@dataclass
class APIConfig:
    """API configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    workers: int = 1
    max_upload_size_mb: int = 10  # Maximum upload file size in MB
    database_path: str = "data/gallery.db"  # SQLite path (used if database_url unset)
    # Full SQLAlchemy URL, e.g. postgresql+psycopg2://fast_api:123456@localhost:5432/fastapi_db
    # Can also be set via the REID_DATABASE_URL environment variable.
    database_url: Optional[str] = None
    # Allowed CORS origins. Restrict to your frontend's origin in production.
    cors_origins: list = None

    def __post_init__(self):
        if self.database_url is None:
            self.database_url = os.environ.get("REID_DATABASE_URL") or None
        if self.cors_origins is None:
            self.cors_origins = [
                "http://localhost:8000",
                "http://127.0.0.1:8000",
                "http://localhost:3000",
                "http://127.0.0.1:3000",
            ]


@dataclass
class LoggingConfig:
    """Logging configuration."""
    log_dir: str = "logs"
    experiment_name: str = "reid_experiment"
    log_interval: int = 10  # Log every N batches
    save_format: str = "json"  # Options: "json", "yaml"


class Config:
    """Main configuration class combining all sub-configurations."""
    
    def __init__(
        self,
        data: Optional[DataConfig] = None,
        model: Optional[ModelConfig] = None,
        training: Optional[TrainingConfig] = None,
        evaluation: Optional[EvaluationConfig] = None,
        detection: Optional[DetectionConfig] = None,
        tracking: Optional[TrackingConfig] = None,
        path: Optional[PathConfig] = None,
        api: Optional[APIConfig] = None,
        logging: Optional[LoggingConfig] = None
    ):
        self.data = data or DataConfig()
        self.model = model or ModelConfig()
        self.training = training or TrainingConfig()
        self.evaluation = evaluation or EvaluationConfig()
        self.detection = detection or DetectionConfig()
        self.tracking = tracking or TrackingConfig()
        self.path = path or PathConfig()
        self.api = api or APIConfig()
        self.logging = logging or LoggingConfig()
        
        # Derived paths
        self.checkpoint_dir = "checkpoints"
        self.output_dir = "outputs"
        
        # Create directories if they don't exist
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.logging.log_dir, exist_ok=True)
    
    def to_dict(self) -> dict:
        """Convert configuration to dictionary."""
        return {
            "data": self.data.__dict__,
            "model": self.model.__dict__,
            "training": self.training.__dict__,
            "evaluation": self.evaluation.__dict__,
            "detection": self.detection.__dict__,
            "tracking": self.tracking.__dict__,
            "path": self.path.__dict__,
            "api": self.api.__dict__,
            "logging": self.logging.__dict__,
            "checkpoint_dir": self.checkpoint_dir,
            "output_dir": self.output_dir
        }


# Default configuration instance
default_config = Config()
