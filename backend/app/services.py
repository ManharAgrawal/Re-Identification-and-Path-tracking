"""
Service layer for the Person Re-ID API.

All model inference, gallery search, and path-reconstruction logic lives here
so that app/main.py stays a thin HTTP layer.
"""

import io
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import Config
from tracking.person_detector import PersonDetector
from tracking.crop_extractor import CropExtractor
from reid.model import ReIDModel, compute_similarity_matrix
from reid.extract_embeddings import load_model_from_checkpoint
from app.database import get_db


ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_MIME_PREFIXES = ("image/jpeg", "image/png", "image/bmp", "image/webp")

logger = logging.getLogger(__name__)


def sanitize_filename(filename: Optional[str]) -> str:
    """
    Reduce an uploaded filename to a safe basename.

    Strips any directory components and characters outside a conservative
    whitelist so the value is safe to store and display.
    """
    if not filename:
        return "upload"
    base = os.path.basename(filename.replace("\\", "/"))
    base = re.sub(r"[^A-Za-z0-9._\- ]", "_", base)
    base = base.strip(" .") or "upload"
    return base[:128]


def _public_metadata(meta: dict) -> dict:
    """
    Strip internal filesystem paths from metadata before it leaves the API.
    """
    out = dict(meta)
    out.pop("image_path", None)
    return out


class ValidationError(Exception):
    """Raised when an uploaded file fails validation."""
    pass


@dataclass
class DetectionResult:
    """A single detected person in an uploaded image."""
    index: int
    bbox: Tuple[int, int, int, int]
    confidence: float
    crop: Optional[np.ndarray] = None
    quality_ok: bool = True
    quality_reason: str = ""


class ReIDService:
    """
    Encapsulates detection, crop extraction, embedding extraction, and
    gallery search. Construct once (typically at app startup) and reuse.
    """

    def __init__(self, config: Optional[Config] = None, device: Optional[str] = None):
        self.config = config or Config()
        self.device = device or ("cuda" if self._cuda_available() else "cpu")

        self.detector: Optional[PersonDetector] = None
        self.crop_extractor: Optional[CropExtractor] = None
        self.model: Optional[ReIDModel] = None
        self.checkpoint_path: Optional[str] = None
        self.checkpoint_available: bool = False
        self._initialized = False
        self.last_duplicates_removed: int = 0

        # Gallery crop storage for safe image URLs
        self.gallery_crops_dir = os.path.join(self.config.api.database_path.rsplit('/', 1)[0] or "data",
                                               "gallery_crops")
        os.makedirs(self.gallery_crops_dir, exist_ok=True)

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    # -- lifecycle ---------------------------------------------------------

    def initialize(self, load_checkpoint: bool = True):
        """Load detector, crop extractor, and Re-ID model."""
        if self._initialized:
            return

        cfg = self.config

        self.detector = PersonDetector(
            model_path=cfg.detection.model_path,
            confidence_threshold=cfg.detection.confidence_threshold,
        )
        self.crop_extractor = CropExtractor(
            min_width=32,
            min_height=64,
            max_aspect_ratio=0.6,
            min_aspect_ratio=0.15,
            blur_threshold=50.0,
        )

        candidate = os.path.join(cfg.checkpoint_dir, "best_model.pth")
        if not os.path.exists(candidate):
            # Try any .pth in the checkpoint dir
            pth_files = [f for f in os.listdir(cfg.checkpoint_dir)
                         if f.endswith(".pth")] if os.path.isdir(cfg.checkpoint_dir) else []
            if pth_files:
                candidate = os.path.join(cfg.checkpoint_dir, sorted(pth_files)[0])

        if load_checkpoint and os.path.exists(candidate):
            try:
                self.model = load_model_from_checkpoint(
                    candidate, cfg, device=self.device, verify=False
                )
                self.checkpoint_path = candidate
                self.checkpoint_available = True
            except Exception as e:
                logger.warning("Failed to load checkpoint %s: %s", candidate, e)
                self.model = self._build_untrained_model(cfg)
        else:
            self.model = self._build_untrained_model(cfg)

        self._initialized = True

    def _build_untrained_model(self, cfg: Config) -> ReIDModel:
        model = ReIDModel(
            num_classes=cfg.data.num_train_identities,
            feature_dim=cfg.model.feature_dim,
            pretrained=cfg.model.pretrained,
            normalize=cfg.model.normalize_features,
            use_classifier=False,
            last_stride=cfg.model.last_stride,
        )
        return model.to(self.device).eval()

    # -- validation ----------------------------------------------------------

    def validate_upload(
        self,
        content: bytes,
        content_type: Optional[str],
        filename: Optional[str],
    ) -> np.ndarray:
        """
        Validate an uploaded image and return it as a BGR numpy array.

        Raises ValidationError on any problem.
        """
        max_bytes = self.config.api.max_upload_size_mb * 1024 * 1024
        if len(content) == 0:
            raise ValidationError("Empty file")
        if len(content) > max_bytes:
            raise ValidationError(
                f"File too large. Maximum size is {self.config.api.max_upload_size_mb}MB."
            )

        ct = (content_type or "").lower()
        ext = os.path.splitext(filename or "")[1].lower()

        mime_ok = any(ct.startswith(p) for p in ALLOWED_MIME_PREFIXES)
        ext_ok = ext in ALLOWED_IMAGE_EXTENSIONS

        # Trust the declared MIME type when present; otherwise fall back to
        # the file extension (clients sometimes send octet-stream or nothing).
        if ct and ct != "application/octet-stream" and not mime_ok:
            raise ValidationError(
                f"Invalid file type '{content_type}'. Upload a JPEG, PNG, BMP, or WebP image."
            )
        if not mime_ok and not ext_ok:
            raise ValidationError(
                "Could not determine file type. Upload a JPEG, PNG, BMP, or WebP image."
            )
        if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise ValidationError(f"Invalid file extension '{ext}'.")

        try:
            pil_image = Image.open(io.BytesIO(content))
            pil_image.verify()
        except Exception:
            raise ValidationError("File is not a valid image.")

        try:
            pil_image = Image.open(io.BytesIO(content)).convert("RGB")
        except Exception:
            raise ValidationError("Could not decode image.")

        image_np = np.array(pil_image)
        if image_np.ndim != 3 or image_np.shape[2] != 3:
            raise ValidationError("Image must be a color (RGB) image.")
        if image_np.shape[0] < 16 or image_np.shape[1] < 16:
            raise ValidationError("Image is too small.")

        # PIL gives RGB; convert to BGR for OpenCV/model pipeline
        return cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    # -- detection / embedding ------------------------------------------------

    @staticmethod
    def _bbox_iou(a: Tuple[float, float, float, float],
                  b: Tuple[float, float, float, float]) -> float:
        """Intersection-over-union of two (x1, y1, x2, y2) boxes."""
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def _dedup_detections(self, detections: List[Tuple]) -> List[Tuple]:
        """
        Merge duplicate boxes for the same person. Detections are
        (x1, y1, x2, y2, confidence); the highest-confidence box wins.
        """
        threshold = self.config.detection.dedup_iou
        if threshold <= 0:
            return detections
        kept: List[Tuple] = []
        for det in sorted(detections, key=lambda d: d[4], reverse=True):
            if all(self._bbox_iou(det[:4], k[:4]) < threshold for k in kept):
                kept.append(det)
        return kept

    def _bbox_quality_reasons(
        self,
        x1: float, y1: float, x2: float, y2: float,
        conf: float,
        img_w: int, img_h: int,
    ) -> Tuple[bool, List[str]]:
        """
        Bbox-level quality gates evaluated before a crop reaches the
        Re-ID model: confidence, relative size, and full-body capture.
        """
        cfg = self.config.detection
        reasons: List[str] = []

        if conf < cfg.confidence_threshold:
            reasons.append(f"confidence {conf:.2f} < {cfg.confidence_threshold}")

        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        img_area = float(img_w) * img_h

        if h / img_h < cfg.min_bbox_height_frac:
            reasons.append(
                f"bbox height {h / img_h:.3f} of image < {cfg.min_bbox_height_frac}"
            )
        if w / img_w < cfg.min_bbox_width_frac:
            reasons.append(
                f"bbox width {w / img_w:.3f} of image < {cfg.min_bbox_width_frac}"
            )
        if (w * h) / img_area < cfg.min_bbox_area_frac:
            reasons.append(
                f"bbox area {(w * h) / img_area:.4f} of image < {cfg.min_bbox_area_frac}"
            )

        if cfg.require_full_body:
            mx = img_w * cfg.edge_margin_frac
            my = img_h * cfg.edge_margin_frac
            touches_edge = (
                x1 <= mx or y1 <= my
                or x2 >= img_w - mx or y2 >= img_h - my
            )
            if touches_edge:
                reasons.append("bbox touches image edge (possible body truncation)")

        return len(reasons) == 0, reasons

    def detect_persons(self, image_bgr: np.ndarray) -> List[DetectionResult]:
        """Run person detection, bbox quality gating, and crop extraction."""
        if self.detector is None or self.crop_extractor is None:
            raise RuntimeError("Service not initialized")

        detections = self.detector.detect(image_bgr, return_confidence=True)
        if not detections:
            return []

        # Drop duplicate boxes for the same person before quality checks
        deduped = self._dedup_detections(detections)
        self.last_duplicates_removed = len(detections) - len(deduped)
        detections = deduped

        img_h, img_w = image_bgr.shape[:2]
        results: List[DetectionResult] = []

        for x1, y1, x2, y2, conf in detections:
            bbox_ok, bbox_reasons = self._bbox_quality_reasons(
                x1, y1, x2, y2, conf, img_w, img_h
            )

            crop = None
            quality_reasons = list(bbox_reasons)
            quality_ok = bbox_ok

            if bbox_ok:
                # Second stage: crop-level checks (size, aspect ratio, blur)
                crop, crop_ok, crop_reason = self.crop_extractor.extract_and_filter(
                    image_bgr, (int(x1), int(y1), int(x2), int(y2)), padding=10
                )
                if not crop_ok:
                    quality_ok = False
                    if crop_reason:
                        quality_reasons.append(crop_reason)

            results.append(DetectionResult(
                index=len(results),
                bbox=(int(x1), int(y1), int(x2), int(y2)),
                confidence=float(conf),
                crop=crop,
                quality_ok=quality_ok,
                quality_reason="; ".join(quality_reasons),
            ))
        return results

    def extract_embedding(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Extract a normalized Re-ID embedding from a BGR crop."""
        if self.model is None:
            raise RuntimeError("Model not initialized")
        emb = self.model.extract_single(crop_bgr).astype(np.float32)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        return emb

    # -- gallery ---------------------------------------------------------------

    def _gallery(self):
        from app.database import get_db
        return get_db()

    def search_gallery(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Search the gallery for the top-k most similar embeddings.

        Returns (matches, gallery_metadata). Similarity scores are raw
        cosine similarities — NOT calibrated identity probabilities.
        """
        db = self._gallery()
        gallery_features, gallery_metadata = db.get_gallery_features()
        if gallery_features is None or len(gallery_features) == 0:
            return [], []

        sims = compute_similarity_matrix(
            np.asarray(query_embedding, dtype=np.float32).reshape(1, -1),
            gallery_features.astype(np.float32),
            metric="cosine",
        )[0]

        top_k = min(top_k, len(sims))
        top_indices = np.argsort(sims)[::-1][:top_k]

        matches = []
        for idx in top_indices:
            meta = _public_metadata(gallery_metadata[int(idx)])
            matches.append({
                "gallery_id": int(meta["id"]),
                "similarity": float(sims[idx]),
                "metadata": meta,
                "image_url": f"/images/{meta['id']}",
            })
        return matches, gallery_metadata

    def save_gallery_crop(self, gallery_id: int, crop_bgr: np.ndarray) -> Optional[str]:
        """Persist a gallery crop image so it can be served safely."""
        try:
            path = os.path.join(self.gallery_crops_dir, f"{gallery_id}.jpg")
            cv2.imwrite(path, crop_bgr)
            return path
        except Exception as e:
            logger.warning("Could not save gallery crop %s: %s", gallery_id, e)
            return None

    def get_gallery_crop_path(self, gallery_id: int) -> Optional[str]:
        """Return the on-disk path of a gallery crop, if it exists."""
        path = os.path.join(self.gallery_crops_dir, f"{gallery_id}.jpg")
        return path if os.path.exists(path) else None

    # -- health -----------------------------------------------------------------

    def health(self) -> Dict:
        return {
            "status": "healthy",
            "checkpoint_available": self.checkpoint_available,
            # Basename only — never expose absolute filesystem paths
            "checkpoint_name": os.path.basename(self.checkpoint_path) if self.checkpoint_path else None,
            "device": self.device,
            "detector_initialized": self.detector is not None,
            "model_initialized": self.model is not None,
            "gallery_size": self._gallery().get_gallery_count() if self._gallery() else 0,
        }


def _market1501_index(filename: str) -> int:
    """Extract the numeric image index from a Market-1501 filename.

    '0001_c1s1_001051_00.jpg' -> 1051. Returns a large fallback so unknown
    names sort last.
    """
    parts = os.path.splitext(os.path.basename(filename))[0].split('_')
    if len(parts) >= 3 and parts[2].isdigit():
        return int(parts[2])
    return 10 ** 9


def get_gallery_person_path(image_id: int) -> Optional[Dict]:
    """
    Build an observed camera path for the person behind a gallery image.

    Groups every gallery row sharing the same dataset ``person_id`` into
    per-camera tracklets ordered by the Market-1501 filename index, then
    emits camera transitions in that order.

    IMPORTANT: Market-1501 is a static image dataset — it has NO real
    timestamps or camera geometry. Ordering uses the filename image index as
    a pseudo-chronological proxy, and the camera layout is schematic only.
    This is an *observed camera sequence*, not verified tracking.
    """
    db = get_db()
    image = db.get_gallery_image(image_id)
    if image is None or image.person_id is None:
        return None

    rows = db.get_gallery_images_by_person(image.person_id)
    if not rows:
        return None

    # Sort all observations by dataset image index (pseudo-chronological)
    rows = sorted(rows, key=lambda r: _market1501_index(r.filename))

    # Group consecutive observations per camera into tracklets
    tracklets = []
    transitions = []
    prev_cam = None
    for row in rows:
        cam = row.camera_id if row.camera_id is not None else "unknown"
        idx = _market1501_index(row.filename)
        if tracklets and tracklets[-1]["camera_id"] == cam:
            t = tracklets[-1]
            t["last_index"] = idx
            t["num_crops"] += 1
            t["images"].append(row.id)
        else:
            tracklets.append({
                "camera_id": cam,
                "track_id": f"cam{cam}_{len(tracklets)}",
                "first_index": idx,
                "last_index": idx,
                "num_crops": 1,
                "source": "gallery_dataset",
                "filename": row.filename,
                "image_url": f"/images/{row.id}",
                "images": [row.id],
            })
        if prev_cam is not None and cam != prev_cam:
            transitions.append({
                "from_camera": prev_cam,
                "to_camera": cam,
                "duration_seconds": None,
                "index_gap": idx,
            })
        prev_cam = cam

    # Market-1501 has no real timestamps: keep them null and expose the
    # filename image index for ordering instead of fabricating times.
    for t in tracklets:
        t["first_timestamp"] = None
        t["last_timestamp"] = None
        t["dataset_index_first"] = t.pop("first_index")
        t["dataset_index_last"] = t.pop("last_index")

    cameras = sorted({t["camera_id"] for t in tracklets},
                     key=lambda c: str(c))
    return {
        "global_id": image_id,
        "person_id": image.person_id,
        "type": "gallery_person_path",
        "confidence": None,
        "tracklets": tracklets,
        "transitions": transitions,
        "intervals": [],
        "num_observations": len(rows),
        "num_cameras": len(cameras),
        "cameras": cameras,
        "ordering": "market1501_filename_index",
        "note": "Market-1501 is a static image dataset: ordering uses the "
                "filename image index as a pseudo-chronological proxy. "
                "No real timestamps, camera geometry, or verified tracking "
                "exist — treat camera transitions as observed dataset "
                "groupings, not confirmed movements.",
    }


class PathService:
    """
    Path reconstruction over saved cross-camera association results.

    Reads outputs/associations.json produced by tracking/cross_camera.py.
    """

    def __init__(self, associations_path: Optional[str] = None):
        self.associations_path = associations_path or os.path.join(
            "outputs", "associations.json"
        )

    def _load(self) -> Optional[Dict]:
        if not os.path.exists(self.associations_path):
            return None
        try:
            with open(self.associations_path, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning("Could not load associations from %s: %s",
                           self.associations_path, e)
            return None

    def get_identity(self, identity_id: int) -> Optional[Dict]:
        """Return a global identity record, or None if not found."""
        data = self._load()
        if data is not None:
            for ident in data.get("identities", []):
                if ident.get("global_id") == identity_id:
                    return ident
        # Fall back to the database (populated by process_cctv_videos.py)
        return self._get_identity_from_db(identity_id)

    def _get_identity_from_db(self, identity_id: int) -> Optional[Dict]:
        try:
            db = get_db()
            for ident in db.get_global_identities():
                if ident["global_id"] == identity_id:
                    members = db.get_identity_tracklets(identity_id)
                    return {
                        "global_id": identity_id,
                        "members": members,
                        "confidence": ident.get("confidence"),
                        "num_tracklets": ident.get("num_tracklets"),
                        "cameras": ident.get("cameras", []),
                    }
        except Exception as e:
            logger.warning("DB identity lookup failed: %s", e)
        return None

    def get_identity_path(self, identity_id: int) -> Optional[Dict]:
        """
        Return chronological tracklets, camera transitions, and time
        intervals for a global identity.
        """
        ident = self.get_identity(identity_id)
        if ident is None:
            return None

        from tracking.cross_camera import identity_path
        path = identity_path(ident)
        path["camera_layout_svg"] = self._camera_layout_svg(ident)
        return path

    def _camera_layout_svg(self, ident: Dict) -> str:
        """
        Render an illustrative camera-layout diagram as inline SVG.

        Cameras are placed on a circle in order of first observation — this is
        a schematic layout, NOT a geographic map. No real-world coordinates
        are invented.
        """
        members = sorted(ident["members"], key=lambda m: m["first_timestamp"])
        cameras = []
        for m in members:
            if m["camera_id"] not in cameras:
                cameras.append(m["camera_id"])

        if not cameras:
            return ""

        import math
        width, height = 420, 320
        cx, cy = width / 2, height / 2
        radius = 110

        pos = {}
        for idx, cam in enumerate(cameras):
            angle = 2 * math.pi * idx / len(cameras) - math.pi / 2
            pos[cam] = (
                cx + radius * math.cos(angle),
                cy + radius * math.sin(angle),
            )

        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" '
            f'aria-label="Illustrative camera layout">',
            f'<rect width="{width}" {height}" fill="#0f172a" rx="12"/>',
        ]

        # Draw transition arrows in chronological order
        for prev, cur in zip(members, members[1:]):
            if prev["camera_id"] == cur["camera_id"]:
                continue
            x1, y1 = pos[prev["camera_id"]]
            x2, y2 = pos[cur["camera_id"]]
            parts.append(
                f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="#38bdf8" stroke-width="2" stroke-dasharray="6 4" '
                f'marker-end="url(#arrow)" opacity="0.8"/>'
            )

        parts.append('<defs><marker id="arrow" markerWidth="8" markerHeight="8" '
                     'refX="7" refY="4" orient="auto">'
                     '<path d="M0,0 L8,4 L0,8 z" fill="#38bdf8"/></marker></defs>')

        # Draw camera nodes
        for cam in cameras:
            x, y = pos[cam]
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="26" fill="#1e293b" '
                f'stroke="#38bdf8" stroke-width="2"/>'
            )
            parts.append(
                f'<text x="{x:.1f}" y="{y + 5:.1f}" text-anchor="middle" '
                f'fill="#e2e8f0" font-size="14" font-family="sans-serif">'
                f'Cam {cam}</text>'
            )

        parts.append(
            f'<text x="{cx}" y="{height - 12}" text-anchor="middle" '
            f'fill="#64748b" font-size="11" font-family="sans-serif">'
            f'Illustrative layout — not to geographic scale</text>'
        )
        parts.append("</svg>")
        return "".join(parts)

    def list_identities(self) -> List[Dict]:
        """Return summary of all global identities (JSON file + DB)."""
        seen = {}
        data = self._load()
        if data is not None:
            for i in data.get("identities", []):
                seen[i["global_id"]] = {
                    "global_id": i["global_id"],
                    "num_tracklets": i.get("num_tracklets"),
                    "cameras": i.get("cameras"),
                    "confidence": i.get("confidence"),
                }
        try:
            for i in get_db().get_global_identities():
                seen.setdefault(i["global_id"], {
                    "global_id": i["global_id"],
                    "num_tracklets": i.get("num_tracklets"),
                    "cameras": i.get("cameras"),
                    "confidence": i.get("confidence"),
                })
        except Exception as e:
            logger.warning("DB identity list failed: %s", e)
        return [seen[k] for k in sorted(seen)]
