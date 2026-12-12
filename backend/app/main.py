"""
FastAPI Web Application for Person Re-ID

Thin HTTP layer over app.services. All inference lives in the service layer.
"""

import logging
import os
import sys
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Path, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from app.decorators.common import require_service, timed, handle_errors
from app.services import (
    ReIDService, PathService, ValidationError,
    sanitize_filename, _public_metadata, get_gallery_person_path,
)
from app.database import get_db, GalleryImage
from config import Config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


app = FastAPI(
    title="Person Re-Identification API",
    description="API for person detection, re-identification, and tracking",
    version="1.0.0"
)

config = Config()

# CORS — restricted to configured origins; tighten for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.api.cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request, exc):
    """Log internal errors and return a generic message (no internals leaked)."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )

# Global service instances (initialized on startup)
service: Optional[ReIDService] = None
path_service: Optional[PathService] = None
db = None

@app.on_event("startup")
async def startup_event():
    """Initialize models on startup."""
    global service, path_service, db

    logger.info("Initializing models...")

    db = get_db()
    logger.info("Database initialized with %s gallery images", db.get_gallery_count())

    service = ReIDService(config)
    service.initialize(load_checkpoint=True)
    logger.info("ReID service initialized (device=%s, checkpoint=%s)",
                service.device, service.checkpoint_available)

    path_service = PathService(
        associations_path=os.path.join(config.output_dir, "associations.json")
    )

    logger.info("Models initialized successfully")


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Person Re-Identification API",
        "version": "1.0.0",
        "endpoints": {
            "/health": "GET - Health check",
            "/detect": "POST - Detect people in an image",
            "/search": "POST - Search for matching people",
            "/gallery": "GET - Get gallery info",
            "/gallery/upload": "POST - Upload image to gallery",
            "/identities/{id}": "GET - Identity details",
            "/identities/{id}/path": "GET - Chronological identity path",
            "/metrics": "GET - Evaluation metrics",
        }
    }


# ---------------------------------------------------------------------------
# Feature A: Health check
# ---------------------------------------------------------------------------

@app.get("/health")
async def health_check():
    """
    Health check endpoint.

    Confirms the application is running and reports whether the model
    checkpoint is available.
    """
    if service is None:
        return JSONResponse(
            status_code=503,
            content={"status": "starting", "detail": "Service not initialized"},
        )
    return service.health()


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

@require_service(lambda: service)
@timed("detect")
@app.post("/detect")
async def detect_people(file: UploadFile = File(...)):
    """
    Detect people in an uploaded image.

    Returns bounding boxes, confidence scores, and quality flags for each
    detection so the client can let the user pick a person crop.
    """
    content = await file.read()
    try:
        image = service.validate_upload(content, file.content_type, file.filename)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))

    detections = service.detect_persons(image)
    return {
        "success": True,
        "num_detections": len(detections),
        "duplicates_removed": getattr(service, "last_duplicates_removed", 0),
        "detections": [
            {
                "index": d.index,
                "bbox": list(d.bbox),
                "confidence": d.confidence,
                "quality_ok": d.quality_ok,
                "quality_reason": d.quality_reason,
            }
            for d in detections
        ],
    }


# ---------------------------------------------------------------------------
# Feature B: Image search
# ---------------------------------------------------------------------------

@require_service(lambda: service)
@timed("search")
@app.post("/search")
async def search_gallery(
    file: UploadFile = File(...),
    top_k: int = Form(10, ge=1, le=50),
    person_index: Optional[int] = Form(None, ge=0),
):
    """
    Search for matching people in the gallery.

    Accepts an uploaded image, optionally a ``person_index`` selecting which
    detected person to use when multiple people are present. Returns the
    top-k candidate matches with cosine similarity scores and metadata.

    Similarity scores are raw cosine similarities, NOT calibrated identity
    probabilities.
    """
    content = await file.read()
    try:
        image = service.validate_upload(content, file.content_type, file.filename)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return _search_image(image, top_k=top_k, person_index=person_index)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail="Search failed")


@require_service(lambda: service)
@timed("search_batch")
@app.post("/search/batch")
async def search_gallery_batch(
    files: List[UploadFile] = File(...),
    top_k: int = Form(10, ge=1, le=50),
):
    """
    Search the gallery for people across multiple uploaded images at once.

    Each image is processed independently: the best-quality detected person
    crop is embedded and matched against the gallery. Per-file errors are
    reported in that file's result rather than failing the whole request.

    Similarity scores are raw cosine similarities, NOT calibrated identity
    probabilities.
    """
    MAX_BATCH = 10
    if len(files) == 0:
        raise HTTPException(status_code=400, detail="No files provided")
    if len(files) > MAX_BATCH:
        raise HTTPException(
            status_code=400,
            detail=f"Too many files. Maximum batch size is {MAX_BATCH}.",
        )

    results = []
    for file in files:
        filename = file.filename or "upload"
        try:
            content = await file.read()
            image = service.validate_upload(content, file.content_type, file.filename)
            result = _search_image(image, top_k=top_k, person_index=None)
            result["filename"] = sanitize_filename(filename)
            results.append(result)
        except ValidationError as e:
            results.append({
                "success": False,
                "filename": sanitize_filename(filename),
                "error": str(e),
                "matches": [],
            })
        except Exception as e:
            logger.exception("Batch search failed for %s", filename)
            results.append({
                "success": False,
                "filename": sanitize_filename(filename),
                "error": "Processing failed",
                "matches": [],
            })

    return {
        "success": True,
        "batch": True,
        "num_images": len(results),
        "checkpoint_available": service.checkpoint_available,
        "results": results,
        "note": "Similarity scores are cosine similarities, not calibrated "
                "identity probabilities.",
    }


def _search_image(image: np.ndarray, top_k: int, person_index: Optional[int]) -> dict:
    """Run detection + embedding + gallery search for one image (BGR array)."""
    # Detect people
    detections = service.detect_persons(image)
    if not detections:
        return {
            "success": True,
            "message": "No people detected in image",
            "detections": [],
            "matches": [],
        }

    # Select the requested person, or the best-quality/highest-confidence one
    if person_index is not None:
        if person_index < 0 or person_index >= len(detections):
            raise HTTPException(
                status_code=400,
                detail=f"person_index {person_index} out of range "
                       f"(0..{len(detections) - 1})",
            )
        chosen = detections[person_index]
    else:
        good = [d for d in detections if d.quality_ok and d.crop is not None]
        pool = good if good else [d for d in detections if d.crop is not None]
        if not pool:
            return {
                "success": True,
                "message": "No valid person crops found",
                "detections": _serialize_detections(detections),
                "matches": [],
            }
        chosen = max(pool, key=lambda d: d.confidence)

    if chosen.crop is None:
        return {
            "success": True,
            "message": "Selected person crop is not usable",
            "detections": _serialize_detections(detections),
            "matches": [],
        }

    try:
        query_embedding = service.extract_embedding(chosen.crop)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feature extraction failed: {e}")

    matches, _ = service.search_gallery(query_embedding, top_k=top_k)

    if not matches:
        return {
            "success": True,
            "message": "Gallery is empty. Upload images to /gallery/upload first.",
            "detections": _serialize_detections(detections),
            "matches": [],
        }

    return {
        "success": True,
        "num_matches": len(matches),
        "person_index_used": chosen.index,
        "num_people_detected": len(detections),
        "checkpoint_available": service.checkpoint_available,
        "detections": _serialize_detections(detections),
        "matches": matches,
        "note": "Similarity scores are cosine similarities, not calibrated "
                "identity probabilities.",
    }


def _serialize_detections(detections) -> List[dict]:
    return [
        {
            "index": d.index,
            "bbox": list(d.bbox),
            "confidence": d.confidence,
            "quality_ok": d.quality_ok,
            "quality_reason": d.quality_reason,
        }
        for d in detections
    ]


# ---------------------------------------------------------------------------
# Gallery management
# ---------------------------------------------------------------------------

@timed("gallery_info")
@app.get("/gallery")
async def get_gallery_info():
    """Get information about the current gallery."""
    count = db.get_gallery_count()
    if count == 0:
        return {"success": True, "size": 0, "message": "Gallery is empty"}

    _, metadata = db.get_gallery_features()
    return {
        "success": True,
        "size": count,
        "metadata": [_public_metadata(m) for m in metadata],
    }


@require_service(lambda: service)
@timed("gallery_upload")
@app.post("/gallery/upload")
async def upload_to_gallery(file: UploadFile = File(...)):
    """
    Upload an image to the gallery for future searches.

    Detects people, extracts embeddings for each good-quality crop, and
    stores them with metadata and a persisted crop image.
    """
    content = await file.read()
    try:
        image = service.validate_upload(content, file.content_type, file.filename)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))

    detections = service.detect_persons(image)
    if not detections:
        return {"success": True, "message": "No people detected in image", "added": 0}

    added_ids = []
    for det in detections:
        if det.crop is None or not det.quality_ok:
            continue
        try:
            features = service.extract_embedding(det.crop)
        except Exception:
            continue

        features_bytes = features.astype(np.float32).tobytes()
        gallery_id = db.add_gallery_image(
            filename=sanitize_filename(file.filename),
            features=features_bytes,
            bbox=det.bbox,
            confidence=det.confidence,
            quality="good",
        )
        crop_path = service.save_gallery_crop(gallery_id, det.crop)
        if crop_path:
            # Persist image_path on the row
            session = db.get_session()
            try:
                img = session.get(GalleryImage, gallery_id)
                if img is not None:
                    img.image_path = crop_path
                    session.commit()
            finally:
                session.close()
        added_ids.append(gallery_id)

    return {
        "success": True,
        "added": len(added_ids),
        "gallery_ids": added_ids,
        "gallery_size": db.get_gallery_count(),
    }


@timed("gallery_reset")
@app.post("/gallery/reset")
async def reset_gallery():
    """Reset the gallery (clear all images)."""
    if db is None:
        raise HTTPException(status_code=503, detail="Database not initialized")
    db.clear_gallery()
    return {"success": True, "message": "Gallery reset successfully"}


@timed("gallery_image")
@app.get("/images/{image_id}")
async def get_gallery_image(image_id: int = Path(..., ge=1)):
    """
    Serve a persisted gallery crop image.

    Only files inside the managed gallery-crops directory are served.
    """
    path = service.get_gallery_crop_path(image_id) if service else None
    if path is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, media_type="image/jpeg")


# ---------------------------------------------------------------------------
# Feature C: Identity details
# ---------------------------------------------------------------------------

@timed("identity_details")
@app.get("/identities/{identity_id}")
async def get_identity_details(identity_id: int = Path(..., ge=0)):
    """
    Get details for a specific identity.

    If cross-camera association results exist, returns the global identity
    record (member tracklets across cameras). Otherwise falls back to the
    gallery image record with that ID.
    """
    # Prefer cross-camera global identity if available
    if path_service is not None:
        ident = path_service.get_identity(identity_id)
        if ident is not None:
            return {
                "identity_id": ident["global_id"],
                "type": "global_identity",
                "num_tracklets": ident.get("num_tracklets"),
                "cameras": ident.get("cameras"),
                "confidence": ident.get("confidence"),
                "tracklets": ident.get("members"),
            }

    # Fall back to gallery image record
    all_images = db.get_all_gallery_images()
    image = next((img for img in all_images if img.id == identity_id), None)
    if image is None:
        raise HTTPException(status_code=404, detail="Identity not found")

    return {
        "id": image.id,
        "type": "gallery_image",
        "filename": image.filename,
        "bbox": [image.bbox_x1, image.bbox_y1, image.bbox_x2, image.bbox_y2],
        "confidence": image.confidence,
        "quality": image.quality,
        "image_url": f"/images/{image.id}",
        "created_at": image.created_at.isoformat() if image.created_at else None,
    }


# ---------------------------------------------------------------------------
# Feature D: Path reconstruction
# ---------------------------------------------------------------------------

@require_service(lambda: path_service)
@timed("identity_path")
@app.get("/identities/{identity_id}/path")
async def get_identity_path(identity_id: int = Path(..., ge=0)):
    """
    Get the chronological path for an identity: observed tracklets in time
    order, camera transitions, time intervals, and an illustrative camera
    layout diagram.
    """
    path = path_service.get_identity_path(identity_id)
    if path is not None:
        return path

    # Fallback 1: gallery person path — reconstruct the matched person's
    # observed camera sequence across the dataset (Market-1501 images carry
    # person_id/camera_id labels).
    gallery_path = get_gallery_person_path(identity_id)
    if gallery_path is not None:
        return gallery_path

    # Fallback 2: single gallery observation when the image has no
    # person_id label (e.g. user-uploaded gallery images).
    if db is not None:
        image = next(
            (img for img in db.get_all_gallery_images() if img.id == identity_id),
            None,
        )
        if image is not None:
            ts = image.created_at.timestamp() if image.created_at else None
            return {
                "global_id": identity_id,
                "confidence": None,
                "tracklets": [{
                    "camera_id": None,
                    "track_id": identity_id,
                    "first_timestamp": ts,
                    "last_timestamp": ts,
                    "num_crops": 1,
                    "source": "gallery_image",
                    "filename": image.filename,
                    "image_url": f"/images/{image.id}",
                }],
                "transitions": [],
                "intervals": [],
                "note": "Single gallery observation. Cross-camera paths require "
                        "outputs/associations.json from tracking/cross_camera.py.",
            }

    raise HTTPException(
        status_code=404,
        detail="No path found for this identity. "
               "Run the tracklet association pipeline first "
               "(tracking/cross_camera.py) to produce outputs/associations.json.",
    )


@require_service(lambda: path_service)
@timed("identities")
@app.get("/identities")
async def list_identities():
    """List all known global identities from association results."""
    if path_service is None:
        raise HTTPException(status_code=503, detail="Path service not initialized")
    return {"identities": path_service.list_identities()}


# ---------------------------------------------------------------------------
# Feature E: Metrics dashboard data
# ---------------------------------------------------------------------------

@timed("metrics")
@app.get("/metrics")
async def get_metrics():
    """
    Get evaluation metrics from the saved JSON file.
    """
    import json

    metrics_path = os.path.join(config.output_dir, "evaluation_results.json")

    if not os.path.exists(metrics_path):
        # Not an error — evaluation simply hasn't been run yet.
        return {
            "available": False,
            "message": "No evaluation results found. Run the evaluation "
                       "pipeline to produce outputs/evaluation_results.json.",
            "metrics": None,
        }

    try:
        with open(metrics_path, 'r') as f:
            data = json.load(f)
        data.setdefault("available", True)
        return data
    except Exception as e:
        logger.error("Failed to load metrics from %s: %s", metrics_path, e)
        raise HTTPException(status_code=500, detail="Failed to load metrics")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=config.api.host, port=config.api.port)
