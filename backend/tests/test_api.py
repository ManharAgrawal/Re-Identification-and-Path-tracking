"""
Basic API tests for the FastAPI application.

The model stack is replaced with a lightweight fake so tests run without
loading YOLO or the Re-ID network.
"""

import io
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from fastapi.testclient import TestClient

from app import main as main_module
from app.services import ValidationError


class FakeReIDService:
    """Minimal stand-in for ReIDService (no torch/YOLO needed)."""

    def __init__(self, config=None, device=None):
        self.device = "cpu"
        self.checkpoint_available = False
        self.checkpoint_path = None
        self.detector = None
        self.model = None
        self.gallery_crops_dir = "data/gallery_crops"

    def initialize(self, load_checkpoint=True):
        pass

    def health(self):
        return {
            "status": "healthy",
            "checkpoint_available": False,
            "checkpoint_name": None,
            "device": "cpu",
            "detector_initialized": False,
            "model_initialized": False,
            "gallery_size": 0,
        }

    def validate_upload(self, content, content_type, filename):
        if not content:
            raise ValidationError("Empty file")
        if not (content_type or "").startswith("image/"):
            raise ValidationError("Invalid file type.")
        return np.zeros((120, 120, 3), dtype=np.uint8)

    def detect_persons(self, image_bgr):
        return []

    def get_gallery_crop_path(self, image_id):
        return None


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(main_module, "ReIDService", FakeReIDService)
    with TestClient(main_module.app) as c:
        yield c


def _png_bytes() -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (128, 64, 32)).save(buf, format="PNG")
    return buf.getvalue()


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert "checkpoint_available" in data


def test_root(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "endpoints" in res.json()


def test_search_rejects_non_image(client):
    res = client.post(
        "/search",
        files={"file": ("evil.txt", b"not an image", "text/plain")},
        data={"top_k": "10"},
    )
    assert res.status_code == 400


def test_search_no_people(client):
    res = client.post(
        "/search",
        files={"file": ("person.png", _png_bytes(), "image/png")},
        data={"top_k": "10"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["matches"] == []


def test_search_invalid_top_k(client):
    res = client.post(
        "/search",
        files={"file": ("person.png", _png_bytes(), "image/png")},
        data={"top_k": "999"},
    )
    assert res.status_code == 422  # Pydantic validation


def test_identity_not_found(client):
    res = client.get("/identities/99999")
    assert res.status_code == 404


def test_identity_invalid_id(client):
    # Negative IDs are invalid; 0 is valid (global IDs are 0-based)
    res = client.get("/identities/-1")
    assert res.status_code == 422


def test_identity_path_not_found(client):
    res = client.get("/identities/999999/path")
    assert res.status_code == 404


def test_metrics_missing(client):
    res = client.get("/metrics")
    assert res.status_code == 200
    data = res.json()
    assert data["available"] is False


def test_gallery_info(client):
    res = client.get("/gallery")
    assert res.status_code == 200
    assert res.json()["success"] is True


def test_image_not_found(client):
    res = client.get("/images/12345")
    assert res.status_code == 404


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
