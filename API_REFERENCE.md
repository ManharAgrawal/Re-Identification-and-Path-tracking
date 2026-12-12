# API Reference — Person Re-Identification & Multi-Camera Tracking

Base URL (development): `http://127.0.0.1:8000`
Interactive docs (Swagger UI): `http://127.0.0.1:8000/docs`

All inference runs through `backend/app/services.py` (`ReIDService`, `PathService`);
`main.py` is a thin HTTP layer. Similarity scores are **cosine similarities of
L2-normalized embeddings** — they are ranking signals, **not** calibrated
identity probabilities.

---

## 1. `GET /`

**Purpose:** Service info / landing endpoint.

**Parameters:** none.

**Response:**
```json
{
  "service": "Person Re-Identification API",
  "version": "1.0.0",
  "docs": "/docs",
  "endpoints": { "health": "/health", "search": "/search", "...": "..." }
}
```

**Usage:** Quick liveness/branding check. The React frontend lives at
`http://localhost:5173` (Vite dev server), not here.

---

## 2. `GET /health`

**Purpose:** Confirm the app is running and whether a trained checkpoint exists.

**Parameters:** none.

**Response:**
```json
{
  "status": "healthy",
  "checkpoint_available": true,
  "checkpoint_name": "best_model.pth",
  "device": "cpu",
  "gallery_count": 19753,
  "database": "postgresql"
}
```

**Notes:** `checkpoint_name` is a basename only — internal filesystem paths are
never exposed. `gallery_count`/`database` reflect the configured DB
(SQLite by default, PostgreSQL when `REID_DATABASE_URL` is set).

**Usage:** Load-balancer health checks; the frontend polls this to show a
status badge.

---

## 3. `POST /detect`

**Purpose:** Run person detection (YOLOv11n) on an uploaded image and return
bounding boxes — useful for previewing what the detector sees before searching.

**Request:** `multipart/form-data`

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | file | yes | JPEG/PNG/BMP/WebP, ≤ `max_upload_size_mb` (default 10 MB) |

**Response:**
```json
{
  "num_detections": 2,
  "detections": [
    {
      "index": 0,
      "bbox": {"x1": 120, "y1": 40, "x2": 300, "y2": 420},
      "confidence": 0.91,
      "crop": "/images/... "
    }
  ]
}
```

(`crop` is omitted in current responses; `bbox` is pixel coordinates in the
uploaded image.)

**Errors:** 400 invalid/oversized file · 503 service not ready.

---

## 4. `POST /search` ⭐ (main endpoint)

**Purpose:** Single-image person search. Detects people, picks (or lets you
choose) a crop, embeds it, and returns the top-K gallery matches.

**Request:** `multipart/form-data`

| Field | Type | Required | Default | Description |
|---|---|---|---|---|
| `file` | file | yes | — | Query image |
| `top_k` | int | no | 10 | Number of matches, 1–50 |
| `person_index` | int | no | best | Which detected person to use (0-based). Omit → highest-quality crop auto-selected |

**Response:**
```json
{
  "query_id": "a1b2...",
  "num_people_detected": 2,
  "person_index_used": 0,
  "num_matches": 10,
  "matches": [
    {
      "rank": 1,
      "gallery_id": 53,
      "similarity": 0.83,
      "image_url": "/images/53",
      "metadata": { "filename": "query/0001_c1s1_001051_00.jpg",
                    "person_id": 1, "camera_id": 1, "quality": "good" }
    }
  ],
  "note": "Similarity is cosine similarity..."
}
```

**How matching works:** query embedding → cosine similarity against every
gallery feature vector → top-K by score. If no person is detected, the whole
image is embedded instead.

**Usage (curl):**
```bash
curl -X POST http://localhost:8000/search \
  -F "file=@photo.jpg" -F "top_k=10"
```

**Errors:** 400 bad file · 422 `top_k`/`person_index` out of range · 503 model
not loaded.

---

## 5. `POST /search/batch`

**Purpose:** Search multiple images at once (max 10). Each image is processed
independently; per-file failures don't fail the batch.

**Request:** `multipart/form-data`

| Field | Type | Required | Description |
|---|---|---|---|
| `files` | file[] | yes | Up to 10 images |
| `top_k` | int | no | Matches per image (default 10) |

**Response:**
```json
{
  "batch": true,
  "num_images": 3,
  "checkpoint_available": true,
  "results": [
    { "filename": "a.jpg", "num_matches": 10, "matches": [ ... ] },
    { "filename": "b.jpg", "error": "No person detected", "matches": [] },
    { "filename": "c.png", "num_matches": 10, "matches": [ ... ] }
  ],
  "note": "..."
}
```

**Usage:** bulk queries; the frontend groups match cards per file. Auto-selects
the best person per image (`person_index` doesn't apply).

---

## 6. `GET /gallery`

**Purpose:** Gallery statistics and sample records.

**Response:**
```json
{ "count": 19753, "sample": [ { "id": 1, "filename": "...", "quality": "good", ... } ] }
```

**Usage:** verify the DB was populated (e.g. after
`backend/scripts/load_market1501_gallery.py`).

---

## 7. `POST /gallery/upload`

**Purpose:** Add user images to the searchable gallery (each becomes its own
gallery entry with an embedding).

**Request:** `multipart/form-data` — `file` (one image per call; call repeatedly
for many).

**Response:** `{ "id": 19754, "filename": "...", "message": "..." }`

**Usage:** the frontend's "Add to gallery" button loops over selected files.

---

## 8. `POST /gallery/reset`

**Purpose:** Delete **all** gallery entries (destructive — confirms intent only
via the UI).

**Response:** `{ "message": "Gallery cleared", "previous_count": 19753 }`

**Usage:** start a clean gallery before loading a different dataset/checkpoint.
Remember: embeddings are checkpoint-specific — after changing checkpoints,
re-extract/reload the gallery or matches will be meaningless.

---

## 9. `GET /images/{image_id}`

**Purpose:** Serve a stored gallery crop image.

- `image_id` — integer ≥ 1 (the `id` from `/search` matches / `/gallery`).
- Only files inside the managed gallery-crop directory are served; arbitrary
  paths are impossible.

**Response:** image bytes (`image/jpeg` etc.), or `404`.

**Usage:** `<img src="/images/53">` in the UI; never returns filesystem paths.

---

## 10. `GET /identities/{identity_id}`

**Purpose:** Identity details — works for **global identities** (from
cross-camera association) and falls back to **gallery images**.

**Response (global identity):**
```json
{ "global_id": 0, "type": "global_identity", "tracklet_count": 4,
  "cameras": [1, 3, 7], "first_seen": "...", "last_seen": "..." }
```

**Response (gallery fallback):**
```json
{ "global_id": 53, "type": "gallery_image", "filename": "...",
  "person_id": 1, "camera_id": 1, "image_url": "/images/53" }
```

**Errors:** 404 unknown ID.

---

## 11. `GET /identities/{identity_id}/path` ⭐

**Purpose:** "Where was this person observed" view. Three modes, tried in order:

### Mode A — Global identity (video tracking pipeline)
When `outputs/associations.json` exists (produced by `tracking/cross_camera.py`
on multi-camera video tracklets):

```json
{
  "global_id": 0,
  "confidence": 0.81,
  "tracklets": [
    { "camera_id": 1, "track_id": "cam1_t4", "first_timestamp": 1700000000,
      "last_timestamp": 1700000060, "num_crops": 12, "source": "tracklet" }
  ],
  "transitions": [ { "from_camera": 1, "to_camera": 3,
                     "duration_seconds": 95 } ],
  "intervals": [ { "start": 1700000000, "end": 1700000200 } ],
  "camera_layout_svg": "<svg ...>"
}
```

Real timestamps, real camera-transition gaps, and a schematic camera layout.

### Mode B — Gallery person path (Market-1501 dataset images) ⭐ NEW
When the ID is a gallery image **with a `person_id` label** (i.e. loaded via
`load_market1501_gallery.py`), the endpoint reconstructs that person's observed
camera sequence:

```json
{
  "global_id": 53,
  "person_id": 1,
  "type": "gallery_person_path",
  "tracklets": [
    { "camera_id": 1, "track_id": "cam1_0", "num_crops": 4,
      "first_timestamp": null, "last_timestamp": null,
      "dataset_index_first": 251, "dataset_index_last": 1051,
      "filename": "query/0001_c1s1_001051_00.jpg",
      "image_url": "/images/53", "source": "gallery_dataset" }
  ],
  "transitions": [ { "from_camera": 1, "to_camera": 5,
                     "duration_seconds": null, "index_gap": 109723 } ],
  "num_observations": 78, "num_cameras": 6,
  "cameras": [1, 2, 3, 5, 6, 7],
  "ordering": "market1501_filename_index",
  "note": "Market-1501 is a static image dataset: ordering uses the filename
           image index as a pseudo-chronological proxy..."
}
```

**How it works:**
1. Look up the gallery image → read its `person_id` label.
2. Fetch **all** gallery rows with that `person_id`.
3. Sort by the Market-1501 filename index (`..._cXsY_NNNNNN_Z.jpg` → `NNNNNN`).
4. Group consecutive same-camera observations into tracklets.
5. Emit a camera transition each time the camera changes.

**Honest limitations:** Market-1501 is a *static image* dataset — there are no
real timestamps or camera geometry. `first_timestamp`/`last_timestamp` are
`null`; ordering uses the filename index (`dataset_index_*`) as a
pseudo-chronological proxy. Camera transitions show **which cameras the dataset
labels this person on and in what index order** — not verified physical
movement. For real tracking you need Mode A (video tracklets).

### Mode C — Single gallery observation (fallback)
Unlabeled uploads (no `person_id`): one tracklet + explanatory `note`.

**Errors:** 404 if the ID exists nowhere · 503 if services failed to init.

---

## 12. `GET /metrics`

**Purpose:** Read benchmark results from `outputs/evaluation_results.json`.

**Response (results exist):**
```json
{ "available": true, "metrics": { "rank1": ..., "rank5": ..., "rank10": ..., "mAP": ... } }
```

**Response (never evaluated):**
```json
{ "available": false, "message": "Evaluation results not found. Run the evaluation pipeline first.", "metrics": null }
```

**Usage:** the dashboard renders Rank-1/5/10 and mAP cards. No results are ever
fabricated — the endpoint reports honestly when evaluation hasn't run.

---

## Cross-cutting behavior

| Concern | Behavior |
|---|---|
| Upload validation | size ≤ 10 MB, JPEG/PNG/BMP/WebP, PIL decode check, min 16×16 px |
| Filenames | sanitized to safe basenames; client paths never trusted |
| Filesystem paths | never returned in JSON; images served only via `/images/{id}` |
| Input validation | Pydantic (`top_k` 1–50, `person_index` ≥ 0, `image_id` ≥ 1) → 422 |
| Errors | 400 client errors with detail; unexpected → generic 500 + server log |
| CORS | restricted to `api.cors_origins` (localhost defaults) |
| DB | SQLite `data/gallery.db` default; `REID_DATABASE_URL` env var → PostgreSQL |
| Logging | request timing via `@timed`, errors logged server-side |

## Populating the gallery from Market-1501

```bash
export REID_DATABASE_URL="postgresql+psycopg2://USER:PASS@localhost:5432/fastapi_db"
python backend/scripts/load_market1501_gallery.py --split query --limit 50   # test
python backend/scripts/load_market1501_gallery.py --split gallery             # full ~19.7k
```

Splits: `train` → `bounding_box_train`, `query` → `query`, `gallery` →
`bounding_box_test`. Filenames encode `person_id`/`camera_id`; junk (`-1`)
images are skipped. Requires a trained checkpoint for meaningful features —
otherwise ImageNet-pretrained (generic) features are used and the script warns.

---

## Offline pipelines (scripts)

These scripts feed the API — none are HTTP endpoints.

### `backend/scripts/train_reid.py` — train the Re-ID model

```bash
python backend/scripts/train_reid.py --epochs 120          # full run
python backend/scripts/train_reid.py --epochs 2 --limit 2000  # smoke test
```

Wraps `reid/train.py` (`ReIDTrainer`) on Market-1501 `bounding_box_train` with
the P×K identity sampler, CE + triplet loss, cosine LR schedule. Saves the
best checkpoint to `checkpoints/best_model.pth`. Options: `--batch-size`,
`--lr`, `--p`, `--k`, `--cpu`. **Required before gallery search or CCTV
tracking produces meaningful results** — without it, ImageNet features are used.

### `backend/scripts/process_cctv_videos.py` — CCTV videos → associations

```bash
python backend/scripts/process_cctv_videos.py \
    --camera 1 --video cam1.mp4 --start-time 1700000000 \
    --camera 2 --video cam2.mp4 --start-time 1700003600
```

Pipeline per video: YOLOv11 person detection → within-camera tracking
(ByteTrack, IoU fallback) → representative crops → tracklet embedding
aggregation (average pooling, L2-normalized) → `TrackletAssociator` →
**`outputs/associations.json`** — which activates Mode A of
`GET /identities/{id}/path` (real timestamps, camera transitions, layout SVG).

| Flag | Default | Meaning |
|---|---|---|
| `--camera` / `--video` | required, repeatable | One pair per camera, same order |
| `--start-time` | none | Unix epoch when each video starts (per-camera clock; cameras are NOT assumed synchronized) |
| `--threshold` | 0.75 | Cross-camera cosine similarity threshold — set it from `evaluate_verified_pairs.py`, not guessed |
| `--frame-stride` | 5 | Process every Nth frame |
| `--det-conf` | 0.5 | YOLO detection confidence |
| `--max-crops` | 10 | Representative crops kept per track |

Timestamps = `start_time + frame_number / video_fps`. Also writes
`outputs/cctv/tracklet_embeddings.npy` + `tracklet_metadata.csv` for
evaluation. Unmatched tracklets stay as separate identities — the associator
never merges conflicting assignments implicitly.

### `backend/scripts/evaluate_verified_pairs.py` — measure real accuracy

```bash
python backend/scripts/evaluate_verified_pairs.py \
    --embeddings outputs/cctv/tracklet_embeddings.npy \
    --metadata outputs/cctv/tracklet_metadata.csv \
    --pairs my_verified_pairs.csv \
    --output outputs/cctv/eval_report.json
```

The only honest way to get an accuracy number on *your* cameras. You manually
label tracklet pairs in a CSV:

```csv
cam_a,track_a,cam_b,track_b,label
1,3,2,7,1
1,3,2,9,0
```

(`label=1` same person, `0` different; cross-camera rows only.) The script
sweeps similarity thresholds (`calibrate_threshold`) and reports
precision/recall/F1 at the best-F1 threshold and at `--threshold`. Use the
resulting `best_threshold` in `process_cctv_videos.py --threshold`.

This evaluates the pairwise matching signal; end-to-end identity quality also
depends on the association policy (ambiguity margin, temporal constraints,
conflict handling) in `tracking/cross_camera.py`.
