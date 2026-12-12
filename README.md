# Person Re-Identification and Path Tracking System

uvicorn backend.app.main:app --reload   # backend
cd frontend && npm run dev              # frontend

A research system for detecting, tracking, and re-identifying people across
multiple camera views, built on the Market-1501 benchmark.

> **Research note.** This is an academic research project. Cross-camera
> identity associations are *predictions* produced by appearance-similarity
> heuristics — they are not verified identities. All reported metrics are
> produced by the evaluation pipeline in `reid/evaluate.py`; no benchmark
> numbers are hardcoded or claimed without a corresponding run artifact.

## Project Structure

```
Re-Identification/
├── backend/                # FastAPI backend + ML pipeline
│   ├── app/                # FastAPI web application
│   │   ├── main.py         # HTTP endpoints (thin layer)
│   │   ├── services.py     # Inference service layer
│   │   ├── database.py     # SQLAlchemy gallery store
│   │   └── decorators/     # Shared route decorators
│   ├── reid/               # Re-ID model, dataset, training, evaluation
│   │   ├── model.py        # ResNet-50 + BatchNorm neck + GAP (2048-d)
│   │   ├── dataset.py      # Market-1501 loader (official split)
│   │   ├── sampler.py      # P×K identity sampler
│   │   ├── losses.py       # CE w/ label smoothing + batch-hard triplet
│   │   ├── train.py        # Training pipeline
│   │   ├── evaluate.py     # CMC / mAP evaluation (Market-1501 protocol)
│   │   └── extract_embeddings.py  # Gallery/query embedding extraction
│   ├── tracking/           # Detection, tracking, cross-camera association
│   │   ├── person_detector.py  # YOLOv11 Nano person detection
│   │   ├── crop_extractor.py   # Quality-filtered crop extraction
│   │   ├── detect_track.py     # Within-camera tracking (IoU / ByteTrack opt.)
│   │   ├── bytetrack_wrapper.py
│   │   ├── tracklet_features.py# Tracklet embedding extraction + aggregation
│   │   └── cross_camera.py     # Cross-camera identity association
│   ├── tests/              # Unit and API tests (conftest.py sets sys.path)
│   ├── scripts/            # Training, gallery loading, CCTV pipeline,
│   │                      # evaluation, dataset download, YOLO sample
│   ├── config.py           # Centralized hyperparameter configuration
│   └── requirements.txt    # Python dependencies
├── yolo11n.pt              # YOLOv11-nano weights (resolved from repo root)
├── frontend/               # React + Vite + Tailwind UI
│   ├── src/
│   │   ├── api.js          # API client (proxied to backend)
│   │   ├── App.jsx
│   │   └── components/     # Header, SearchPanel, MatchGrid,
│   │                       # IdentityPath, MetricsDashboard
│   ├── vite.config.js      # Dev proxy -> http://localhost:8000
│   └── package.json
├── checkpoints/            # Model checkpoints (gitignored)
├── outputs/                # Evaluation results, associations (gitignored)
├── data/                   # Local DB and gallery crops (gitignored)
└── kaggle_dataset/         # Market-1501 data (gitignored)
```

## Key Concepts

- **Track ID**: Identity assigned by a single camera during tracking.
- **Tracklet**: A track within one camera; represented by aggregated
  embeddings (average pooling of per-crop embeddings, L2-normalized).
- **Global Identity**: Cross-camera identity *inferred* by the association
  pipeline. Only created when configurable similarity, temporal, and
  camera-transition constraints are all satisfied.
- **Feature Embedding**: 2048-dimensional vector from the Re-ID model.
- **Embedding fingerprint**: SHA-256 over checkpoint bytes + preprocessing
  config. Embeddings with different fingerprints must never be mixed.

## Installation

```bash
python -m venv evn
source evn/bin/activate
pip install -r backend/requirements.txt
```

## Usage

### Configuration

All hyperparameters live in `config.py` (`Config` dataclass): dataset paths,
model architecture, training, evaluation, detection, tracking, path, API,
and logging settings. `config.api.cors_origins` controls allowed CORS
origins — restrict it before any non-local deployment.

### Running the API

```bash
source evn/bin/activate
# Backend API (run from repo root)
uvicorn backend.app.main:app --reload

# Frontend dev server (separate terminal)
cd frontend && npm install && npm run dev
```

Backend API: `http://127.0.0.1:8000` · Frontend (Vite): `http://localhost:5173`
(the dev server proxies all API calls to the backend). Startup loads `yolo11n.pt` and the Re-ID
checkpoint `checkpoints/best_model.pth` if present; without a checkpoint the
model runs with its configured (possibly pretrained-but-untrained-for-Re-ID)
weights and `/health` reports `checkpoint_available: false`.

### API Endpoints

| Endpoint | Description |
|---|---|
| `GET /health` | Health check + checkpoint availability |
| `POST /detect` | Detect people in an image |
| `POST /search` | Search gallery (multipart: `file`, `top_k`, optional `person_index`) |
| `POST /search/batch` | Batch search, up to 10 images (`files[]`, `top_k`) |
| `GET /gallery` | Gallery info |
| `POST /gallery/upload` | Add detected people to gallery |
| `POST /gallery/reset` | Clear gallery |
| `GET /images/{id}` | Serve a gallery crop image |
| `GET /identities/{id}` | Identity details |
| `GET /identities/{id}/path` | Chronological tracklets, transitions, intervals, camera-layout SVG |
| `GET /identities` | List global identities |
| `GET /metrics` | Evaluation results from `outputs/evaluation_results.json` |

Similarity scores returned by `/search` are raw cosine similarities, **not**
calibrated identity probabilities.

### Training / evaluation pipeline

```bash
# Train the Re-ID model on Market-1501 -> checkpoints/best_model.pth
python backend/scripts/train_reid.py --epochs 120
# quick smoke run: python backend/scripts/train_reid.py --epochs 2 --limit 2000

# Extract gallery/query embeddings with metadata + fingerprints
python -m reid.extract_embeddings

# Run evaluation -> outputs/evaluation_results.json
# Cross-camera association -> outputs/associations.json
python tracking/cross_camera.py --tracklet-csv outputs/tracklet_metadata.csv \
    --embeddings outputs/tracklet_embeddings.npy --output outputs/associations.json
```

### Live CCTV pipeline

```bash
# 1. Train first (required for meaningful features)
python backend/scripts/train_reid.py --epochs 120

# 2. Process camera videos -> tracklets -> cross-camera associations
python backend/scripts/process_cctv_videos.py \
    --camera 1 --video cam1.mp4 --start-time 1700000000 \
    --camera 2 --video cam2.mp4 --start-time 1700003600
# writes outputs/associations.json + outputs/cctv/tracklet_embeddings.npy

# 3. Measure real accuracy on YOUR footage:
#    label same/different-person tracklet pairs in a CSV
#    (cam_a,track_a,cam_b,track_b,label), then:
python backend/scripts/evaluate_verified_pairs.py \
    --embeddings outputs/cctv/tracklet_embeddings.npy \
    --metadata outputs/cctv/tracklet_metadata.csv \
    --pairs my_verified_pairs.csv \
    --output outputs/cctv/eval_report.json
```

`--start-time` is each camera's own epoch offset — cameras are NOT assumed
synchronized. Timestamps derive from frame numbers / video FPS. The
`--threshold` on `process_cctv_videos.py` should be set from step 3's
`best_threshold`, not guessed.

### Tests

```bash
pytest backend/tests/ -v
```

All test modules import the current flat layout (`app.*`, `reid.*`,
`tracking.*`); `backend/tests/conftest.py` puts `backend/` on `sys.path`.
Two obsolete test modules for removed packages (`utils.logger`,
`tracking.path_reconstruction`) were deleted.

## Security & Privacy

Implemented safeguards:

- Upload validation: MIME type, extension, size limit, and image decode checks.
- Filenames are sanitized to a safe basename before storage.
- `/images/{id}` only serves files inside the managed gallery-crops
  directory; identifiers are integer-validated.
- API responses strip internal filesystem paths.
- CORS is restricted to `config.api.cors_origins`.
- No secrets are stored in the repository; `.env*` is gitignored.
- Unhandled exceptions are logged server-side and return a generic 500.

**Limitations / deployment requirements:**

- There is **no authentication or authorization**. Do not expose this service
  to untrusted networks or use it with private datasets/videos without
  adding auth first.
- Uploaded images and gallery crops are stored on local disk
  (`data/gallery_crops/`) and in a local SQLite DB (`data/gallery.db`).
  Define a retention policy before production use; nothing is auto-deleted.
- Person detection/tracking on video should only be run on footage the
  operator is authorized to process.

## Known Limitations

- ByteTrack is optional; the default within-camera tracker is a simple
  IoU-based tracker.
- Cross-camera association uses appearance embeddings plus optional temporal
  and camera-transition constraints; it does not model camera topology or
  real travel times, and unsynchronized clocks disable temporal checks.
- Camera layout diagrams in the UI are illustrative, not geographic.
- Re-ID accuracy depends entirely on the trained checkpoint; without one,
  embeddings are not meaningful for identification.

## Reproducibility

- Random seeds are configurable via `config.training.seed`.
- Dataset splits follow the official Market-1501 protocol (train / query /
  gallery kept separate; query and gallery never mixed in training).
- Every embedding export records checkpoint path, preprocessing config,
  model config, and a fingerprint in `*_extraction_info.json` and the
  metadata CSV.
- Evaluation artifacts are written to `outputs/` (gitignored).
