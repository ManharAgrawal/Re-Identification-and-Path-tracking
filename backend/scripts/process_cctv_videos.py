"""
Process CCTV videos into cross-camera identity associations.

Pipeline per video: YOLO person detection -> within-camera tracking
(ByteTrack/SimpleTracker) -> representative crops -> tracklet embedding
aggregation -> cross-camera association -> outputs/associations.json
(consumed by GET /identities/{id}/path mode A).

Usage (from repo root):
    source evn/bin/activate
    python backend/scripts/process_cctv_videos.py \
        --camera 1 --video cam1.mp4 --start-time 1700000000 \
        --camera 2 --video cam2.mp4 --start-time 1700003600

Timestamps are derived from frame numbers / video FPS plus --start-time.
Cameras are NOT assumed synchronized — pass each camera's own start epoch,
or omit it (timestamps stay video-relative).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from config import Config


def main():
    parser = argparse.ArgumentParser(description="CCTV video -> associations.json")
    parser.add_argument('--camera', type=int, action='append', required=True,
                        dest='cameras', help='Camera ID (repeatable, one per --video)')
    parser.add_argument('--video', type=str, action='append', required=True,
                        dest='videos', help='Video path (repeatable, same order as --camera)')
    parser.add_argument('--start-time', type=float, action='append', default=None,
                        dest='start_times',
                        help='Unix epoch seconds when each video starts (optional, repeatable)')
    parser.add_argument('--output-dir', type=str, default='outputs/cctv')
    parser.add_argument('--threshold', type=float, default=0.75,
                        help='Cross-camera cosine similarity threshold')
    parser.add_argument('--frame-stride', type=int, default=5,
                        help='Process every Nth frame (speeds up long videos)')
    parser.add_argument('--max-crops', type=int, default=10,
                        help='Representative crops kept per track')
    parser.add_argument('--det-conf', type=float, default=0.5,
                        help='YOLO detection confidence')
    parser.add_argument('--checkpoint', type=str, default=None)
    args = parser.parse_args()

    if len(args.cameras) != len(args.videos):
        print("ERROR: --camera and --video counts must match")
        sys.exit(1)
    start_times = args.start_times or [None] * len(args.videos)
    if len(start_times) != len(args.videos):
        print("ERROR: --start-time count must match --video count")
        sys.exit(1)

    config = Config()
    os.makedirs(args.output_dir, exist_ok=True)

    # --- Re-ID model for tracklet embeddings -------------------------------
    import torch
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    from reid.extract_embeddings import load_model_from_checkpoint
    from reid.model import ReIDModel

    ckpt_dir = config.checkpoint_dir
    pths = [f for f in os.listdir(ckpt_dir) if f.endswith('.pth')] \
        if os.path.isdir(ckpt_dir) else []
    ckpt = args.checkpoint or (os.path.join(ckpt_dir, sorted(pths)[0]) if pths else None)
    if ckpt and os.path.exists(ckpt):
        print(f"Loading checkpoint: {ckpt}")
        model = load_model_from_checkpoint(ckpt, config, device=device)
    else:
        print("WARNING: no checkpoint — using ImageNet-pretrained backbone "
              "(associations will be weak). Train first: scripts/train_reid.py")
        model = ReIDModel(
            num_classes=config.data.num_train_identities,
            feature_dim=config.model.feature_dim,
            pretrained=config.model.pretrained,
            normalize=config.model.normalize_features,
            use_classifier=False,
            last_stride=config.model.last_stride,
        ).to(device).eval()

    # --- Per-camera tracking -------------------------------------------------
    from tracking.detect_track import VideoProcessor
    from tracking.tracklet_features import Tracklet, TrackletFeatureExtractor
    from tracking.cross_camera import (
        TrackletAssociator, AssociationConfig, tracklets_to_records,
        save_association_results,
    )

    all_tracklets = []
    for cam_id, video, start_ts in zip(args.cameras, args.videos, start_times):
        print(f"\n=== Camera {cam_id}: {video} ===")
        proc = VideoProcessor(
            camera_id=cam_id,
            output_dir=os.path.join(args.output_dir, 'tracks'),
            detection_confidence=args.det_conf,
            frame_stride=args.frame_stride,
            max_retained_crops=args.max_crops,
        )
        proc.process_video(video, save_metadata=True)

        fps = proc.video_fps or 30.0
        base_ts = start_ts if start_ts is not None else 0.0
        for tid, track in proc.tracks.items():
            if not track.crop_paths:
                continue
            first_ts = base_ts + track.first_frame / fps
            last_ts = base_ts + track.last_frame / fps
            all_tracklets.append(Tracklet(
                track_id=tid,
                camera_id=cam_id,
                crop_paths=track.crop_paths,
                first_frame=track.first_frame,
                last_frame=track.last_frame,
                first_timestamp=first_ts,
                last_timestamp=last_ts,
            ))
        print(f"  camera {cam_id}: {len(proc.tracks)} tracks, "
              f"{sum(len(t.crop_paths) for t in proc.tracks.values())} crops")

    if not all_tracklets:
        print("\nNo tracklets produced — check videos/detector.")
        sys.exit(1)

    # --- Tracklet embeddings --------------------------------------------------
    print(f"\nExtracting embeddings for {len(all_tracklets)} tracklets...")
    extractor = TrackletFeatureExtractor(model, normalize=True)
    extractor.process_tracklets(all_tracklets, device=device)

    # --- Cross-camera association ---------------------------------------------
    records = tracklets_to_records(all_tracklets)
    print(f"{len(records)} tracklet records ready for association")

    # Persist embeddings + metadata so verified-pairs evaluation can run later
    from tracking.tracklet_features import (
        save_tracklet_embeddings, save_tracklet_metadata,
    )
    emb_path = os.path.join(args.output_dir, 'tracklet_embeddings.npy')
    meta_path = os.path.join(args.output_dir, 'tracklet_metadata.csv')
    save_tracklet_embeddings(all_tracklets, emb_path)
    save_tracklet_metadata(all_tracklets, meta_path)
    print(f"Saved embeddings: {emb_path}\nSaved metadata: {meta_path}")

    assoc_cfg = AssociationConfig(similarity_threshold=args.threshold)
    associator = TrackletAssociator(assoc_cfg)
    associator.add_tracklets(records)
    result = associator.associate()

    out_path = os.path.join('outputs', 'associations.json')
    save_association_results(result, out_path)

    # Persist to the app database (SQLite or Postgres via REID_DATABASE_URL)
    try:
        from app.database import get_db
        get_db().replace_tracking_results(records, result)
        print("Persisted tracklets/identities to database")
    except Exception as e:
        print(f"WARNING: could not persist to database: {e}")

    ids = result.get('identities', [])
    print(f"\nAssociation complete: {len(ids)} global identities "
          f"from {len(records)} tracklets")
    print(f"Saved: {out_path}")
    print("GET /identities/{id}/path now returns real multi-camera paths.")


if __name__ == '__main__':
    main()
