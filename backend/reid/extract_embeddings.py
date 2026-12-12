"""
Feature Extraction for Person Re-ID

This module provides functionality for extracting feature embeddings
from images using a trained Re-ID model.
"""

import torch
import numpy as np
from torch.utils.data import DataLoader
from typing import List, Tuple, Optional, Dict
from tqdm import tqdm
import csv
import os
import json
import hashlib
from datetime import datetime
from reid.model import ReIDModel
from reid.dataset import Market1501Dataset, get_test_transforms
from config import Config


def compute_embedding_fingerprint(
    checkpoint_path: Optional[str] = None,
    preprocessing_info: Optional[dict] = None,
    model_config: Optional[dict] = None
) -> str:
    """
    Compute a fingerprint that uniquely identifies an embedding extraction setup.

    The fingerprint combines:
      - SHA-256 of the checkpoint file bytes (when provided)
      - A canonical JSON serialization of the preprocessing configuration
      - Model architecture parameters that affect the embedding space

    Embeddings produced under different fingerprints MUST NOT be mixed:
    they live in different feature spaces and cosine similarity between them
    is meaningless.

    Args:
        checkpoint_path: Path to the .pth checkpoint used for extraction.
        preprocessing_info: Dict describing preprocessing (input size,
            normalization, resize mode, etc.).
        model_config: Dict of model parameters (feature_dim, backbone,
            last_stride, normalize).

    Returns:
        Hex-encoded SHA-256 fingerprint string.
    """
    h = hashlib.sha256()

    if checkpoint_path is not None:
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        with open(checkpoint_path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    else:
        h.update(b"__no_checkpoint__")

    canonical = {
        "preprocessing": preprocessing_info or {},
        "model": model_config or {},
    }
    h.update(json.dumps(canonical, sort_keys=True, default=str).encode("utf-8"))

    return h.hexdigest()


def _canonical_preprocessing(config: Config) -> dict:
    """Extract preprocessing-relevant settings from a Config object."""
    return {
        "input_height": config.model.input_height,
        "input_width": config.model.input_width,
        "normalize_features": config.model.normalize_features,
        "feature_dim": config.model.feature_dim,
        "backbone": config.model.backbone,
        "last_stride": config.model.last_stride,
        "resize_mode": "resize_256x128",
        "color_order": "BGR->RGB",
        "normalize_mean": [0.485, 0.456, 0.406],
        "normalize_std": [0.229, 0.224, 0.225],
    }


def _canonical_model_config(config: Config) -> dict:
    """Extract model architecture parameters from a Config object."""
    return {
        "backbone": config.model.backbone,
        "feature_dim": config.model.feature_dim,
        "last_stride": config.model.last_stride,
        "normalize": config.model.normalize_features,
    }


def load_model_from_checkpoint(
    checkpoint_path: str,
    config: Optional[Config] = None,
    device: str = "cpu",
    verify: bool = True
) -> ReIDModel:
    """
    Load a ReIDModel from a training checkpoint.

    Args:
        checkpoint_path: Path to the .pth checkpoint.
        config: Config object; defaults to Config().
        device: Device string for the returned model.
        verify: Whether to validate checkpoint/config compatibility first.

    Returns:
        ReIDModel in eval mode on the requested device.
    """
    config = config or Config()

    if verify and not validate_checkpoint_compatibility(checkpoint_path, config):
        raise RuntimeError(
            f"Checkpoint {checkpoint_path} failed compatibility validation"
        )

    model = ReIDModel(
        num_classes=config.data.num_train_identities,
        feature_dim=config.model.feature_dim,
        pretrained=False,
        normalize=config.model.normalize_features,
        use_classifier=False,
        last_stride=config.model.last_stride,
    )

    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)

    model = model.to(device)
    model.eval()
    return model


def extract_features(
    model: ReIDModel,
    dataset: Market1501Dataset,
    batch_size: int = 128,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    return_metadata: bool = False
) -> Tuple[np.ndarray, np.ndarray, Optional[List[dict]]]:
    """
    Extract feature embeddings from a dataset.
    
    Args:
        model: Trained Re-ID model.
        dataset: Dataset to extract features from.
        batch_size: Batch size for extraction.
        device: Device to run extraction on.
        return_metadata: Whether to return image path metadata.
        
    Returns:
        Tuple of (features, labels, metadata) where features is (num_samples, 2048),
        labels is (num_samples,), and metadata is a list of dicts with image paths.
    """
    model = model.to(device)
    model.eval()
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    features_list = []
    labels_list = []
    metadata_list = []
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(tqdm(dataloader, desc="Extracting features")):
            images = images.to(device)
            
            # Extract features
            features = model.get_features(images)
            
            features_list.append(features.cpu().numpy())
            labels_list.append(labels.numpy())
            
            # Collect metadata if requested
            if return_metadata:
                start_idx = batch_idx * batch_size
                end_idx = start_idx + len(labels)
                for i in range(len(labels)):
                    img_idx = start_idx + i
                    if img_idx < len(dataset.image_paths):
                        metadata_list.append({
                            "image_path": dataset.image_paths[img_idx],
                            "person_id": int(dataset.labels[img_idx]),
                            "camera_id": int(dataset.camera_ids[img_idx]) if hasattr(dataset, 'camera_ids') else None
                        })
    
    features = np.concatenate(features_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    
    if return_metadata:
        return features, labels, metadata_list
    return features, labels, None


def extract_query_gallery_features(
    model: ReIDModel,
    dataset_root: str,
    batch_size: int = 128,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    return_metadata: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[List[dict]], Optional[List[dict]]]:
    """
    Extract features for query and gallery datasets.
    
    Args:
        model: Trained Re-ID model.
        dataset_root: Root directory of Market-1501 dataset.
        batch_size: Batch size for extraction.
        device: Device to run extraction on.
        return_metadata: Whether to return image path metadata.
        
    Returns:
        Tuple of (query_features, query_labels, gallery_features, gallery_labels, 
                 query_metadata, gallery_metadata).
    """
    # Load query dataset
    query_dataset = Market1501Dataset(
        root_dir=dataset_root,
        transform=get_test_transforms(),
        mode="query",
        verify_counts=False,
        parse_camera_id=True
    )
    
    # Load gallery dataset
    gallery_dataset = Market1501Dataset(
        root_dir=dataset_root,
        transform=get_test_transforms(),
        mode="gallery",
        verify_counts=False,
        parse_camera_id=True
    )
    
    print(f"Extracting features from {len(query_dataset)} query images...")
    query_features, query_labels, query_metadata = extract_features(
        model, query_dataset, batch_size, device, return_metadata=return_metadata
    )
    
    print(f"Extracting features from {len(gallery_dataset)} gallery images...")
    gallery_features, gallery_labels, gallery_metadata = extract_features(
        model, gallery_dataset, batch_size, device, return_metadata=return_metadata
    )
    
    return query_features, query_labels, gallery_features, gallery_labels, query_metadata, gallery_metadata


def extract_embeddings_from_images(
    model: ReIDModel,
    images: List[np.ndarray],
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
) -> np.ndarray:
    """
    Extract features from a list of images.
    
    Args:
        model: Trained Re-ID model.
        images: List of images as numpy arrays (BGR format).
        device: Device to run extraction on.
        
    Returns:
        Feature embeddings of shape (num_images, 2048).
    """
    model = model.to(device)
    model.eval()
    
    return model.extract_batch(images)


def save_embeddings_with_metadata(
    features: np.ndarray,
    metadata: List[dict],
    output_dir: str,
    prefix: str,
    checkpoint_path: str = None,
    preprocessing_info: dict = None
):
    """
    Save embeddings and metadata to files.
    
    Args:
        features: Feature embeddings array (num_samples, 2048).
        metadata: List of metadata dictionaries.
        output_dir: Directory to save files.
        prefix: Prefix for output filenames.
        checkpoint_path: Path to checkpoint used for extraction.
        preprocessing_info: Dictionary with preprocessing configuration.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Compute fingerprint binding embeddings to checkpoint + preprocessing
    model_config = None
    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            saved_cfg = ckpt.get("config") or {}
            model_config = saved_cfg.get("model") if isinstance(saved_cfg, dict) else None
        except Exception:
            model_config = None

    fingerprint = compute_embedding_fingerprint(
        checkpoint_path=checkpoint_path,
        preprocessing_info=preprocessing_info,
        model_config=model_config,
    )

    # Save embeddings as NumPy file
    embeddings_path = os.path.join(output_dir, f"{prefix}_embeddings.npy")
    np.save(embeddings_path, features)
    print(f"Saved embeddings to {embeddings_path}")

    # Save metadata as CSV — one row per embedding, order preserved.
    # The fingerprint column lets loaders detect accidental mixing of
    # embeddings produced by different checkpoints/preprocessing configs.
    csv_path = os.path.join(output_dir, f"{prefix}_metadata.csv")
    fieldnames = ["image_path", "person_id", "camera_id", "embedding_fingerprint"]
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for meta in metadata:
            row = {k: meta.get(k) for k in ("image_path", "person_id", "camera_id")}
            row["embedding_fingerprint"] = fingerprint
            writer.writerow(row)
    print(f"Saved metadata to {csv_path}")

    # Save extraction info
    extraction_info = {
        "checkpoint_path": checkpoint_path,
        "preprocessing": preprocessing_info,
        "model_config": model_config,
        "embedding_fingerprint": fingerprint,
        "num_samples": len(features),
        "feature_dim": features.shape[1],
        "timestamp": datetime.now().isoformat()
    }

    info_path = os.path.join(output_dir, f"{prefix}_extraction_info.json")
    with open(info_path, 'w') as f:
        json.dump(extraction_info, f, indent=2)
    print(f"Saved extraction info to {info_path}")
    print(f"Embedding fingerprint: {fingerprint[:16]}...")


def validate_checkpoint_compatibility(
    checkpoint_path: str,
    expected_config=None
) -> bool:
    """
    Validate checkpoint compatibility with current configuration.

    Args:
        checkpoint_path: Path to checkpoint file.
        expected_config: Expected configuration. May be a Config object or a
            dict with a "model" sub-dict (as produced by Config.to_dict()).
            If None, only structural checks are performed.

    Returns:
        True if checkpoint is compatible, False otherwise.
    """
    if not os.path.exists(checkpoint_path):
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        return False

    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        # Check if config is saved in checkpoint
        checkpoint_config = checkpoint.get("config")
        if checkpoint_config and expected_config is not None:
            # Normalize expected_config to the nested dict form
            if hasattr(expected_config, "to_dict"):
                expected_config = expected_config.to_dict()
            elif hasattr(expected_config, "model") and not isinstance(expected_config, dict):
                expected_config = {"model": expected_config.model.__dict__}

            ckpt_model = checkpoint_config.get("model", {})
            exp_model = expected_config.get("model", expected_config)

            # Compare parameters that determine the embedding space
            for key in ("feature_dim", "last_stride", "backbone",
                        "input_height", "input_width", "normalize_features"):
                ckpt_val = ckpt_model.get(key)
                exp_val = exp_model.get(key)
                if ckpt_val is not None and exp_val is not None and ckpt_val != exp_val:
                    print(f"WARNING: Model config mismatch on '{key}': "
                          f"checkpoint={ckpt_val}, expected={exp_val}")
                    return False

        print(f"Checkpoint validation passed: {checkpoint_path}")
        return True
    except Exception as e:
        print(f"ERROR: Failed to validate checkpoint: {e}")
        return False


def load_embeddings_with_metadata(
    embeddings_path: str,
    metadata_path: str,
    expected_fingerprint: Optional[str] = None
) -> Tuple[np.ndarray, List[dict], str]:
    """
    Load embeddings and metadata, verifying row alignment and fingerprint
    consistency.

    This function refuses to silently mix embeddings produced by different
    checkpoints or incompatible preprocessing configurations: it raises
    ValueError if the metadata rows carry more than one fingerprint, or if
    ``expected_fingerprint`` is provided and does not match.

    Args:
        embeddings_path: Path to the .npy embeddings file.
        metadata_path: Path to the metadata CSV file.
        expected_fingerprint: Optional fingerprint the caller requires.

    Returns:
        Tuple of (embeddings, metadata_rows, fingerprint).
    """
    if not os.path.exists(embeddings_path):
        raise FileNotFoundError(f"Embeddings not found: {embeddings_path}")
    if not os.path.exists(metadata_path):
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    embeddings = np.load(embeddings_path)

    with open(metadata_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if len(rows) != len(embeddings):
        raise ValueError(
            f"Row misalignment: {len(embeddings)} embeddings vs "
            f"{len(rows)} metadata rows"
        )

    # Collect fingerprints present in the metadata
    fingerprints = {row.get("embedding_fingerprint") for row in rows}
    fingerprints.discard(None)
    fingerprints.discard("")

    if len(fingerprints) > 1:
        raise ValueError(
            f"Metadata contains {len(fingerprints)} distinct embedding "
            f"fingerprints — embeddings were produced by mixed "
            f"checkpoints/preprocessing and must not be combined"
        )

    fingerprint = next(iter(fingerprints), None)

    if expected_fingerprint is not None and fingerprint is not None \
            and fingerprint != expected_fingerprint:
        raise ValueError(
            f"Fingerprint mismatch: file has {fingerprint[:16]}..., "
            f"expected {expected_fingerprint[:16]}..."
        )

    # Normalize numeric fields back to native types
    for row in rows:
        for key in ("person_id", "camera_id"):
            if row.get(key) not in (None, ""):
                try:
                    row[key] = int(row[key])
                except ValueError:
                    pass

    return embeddings, rows, fingerprint


if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    
    from config import Config
    
    # Load config
    config = Config()
    
    # Validate checkpoint
    checkpoint_path = os.path.join(config.checkpoint_dir, "best_model.pth")
    if not validate_checkpoint_compatibility(checkpoint_path, config):
        print("ERROR: Checkpoint validation failed")
        sys.exit(1)

    # Load model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model_from_checkpoint(checkpoint_path, config, device=device)
    print(f"Loaded checkpoint from {checkpoint_path}")

    # Extract features with metadata
    query_features, query_labels, gallery_features, gallery_labels, query_metadata, gallery_metadata = extract_query_gallery_features(
        model,
        config.data.dataset_root,
        batch_size=config.evaluation.batch_size,
        device=device,
        return_metadata=True
    )

    print(f"\nQuery features shape: {query_features.shape}")
    print(f"Gallery features shape: {gallery_features.shape}")

    # Save with metadata — preprocessing info must match _canonical_preprocessing
    preprocessing_info = _canonical_preprocessing(config)
    
    save_embeddings_with_metadata(
        query_features,
        query_metadata,
        config.output_dir,
        "query",
        checkpoint_path=checkpoint_path,
        preprocessing_info=preprocessing_info
    )
    
    save_embeddings_with_metadata(
        gallery_features,
        gallery_metadata,
        config.output_dir,
        "gallery",
        checkpoint_path=checkpoint_path,
        preprocessing_info=preprocessing_info
    )
    
    print(f"\nEmbeddings and metadata saved to {config.output_dir}")
