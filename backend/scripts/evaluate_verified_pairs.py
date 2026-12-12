"""
Evaluate cross-camera matching on manually verified tracklet pairs.

This produces REAL precision/recall/F1 numbers for your cameras — the honest
way to answer "how accurate is it on my footage?".

Workflow:
  1. Run process_cctv_videos.py -> outputs/cctv/tracklet_embeddings.npy +
     tracklet_metadata.csv (track_id/camera_id per row).
  2. Manually label pairs: watch the crops, decide which (camera,track)
     pairs are the same person. Write a CSV:

       cam_a,track_a,cam_b,track_b,label
       1,3,2,7,1        <- same person (positive)
       1,3,2,9,0        <- different people (negative)

     Rows must be cross-camera (cam_a != cam_b). Label 1 = same identity.
  3. Run this script:

       python backend/scripts/evaluate_verified_pairs.py \
           --embeddings outputs/cctv/tracklet_embeddings.npy \
           --metadata outputs/cctv/tracklet_metadata.csv \
           --pairs my_verified_pairs.csv \
           --output outputs/cctv/eval_report.json

Outputs a threshold-calibration sweep (best F1 threshold) plus precision/
recall/F1 at that threshold and at --threshold.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tracking.cross_camera import calibrate_threshold, evaluate_matching


def load_tracklet_keys(metadata_csv: str):
    """Read (camera_id, track_id) keys aligned with embeddings rows."""
    keys = []
    with open(metadata_csv, newline='') as f:
        for row in csv.DictReader(f):
            keys.append((int(row['camera_id']), int(row['track_id'])))
    return keys


def load_verified_pairs(pairs_csv: str):
    """Return (positives, all_labeled_pairs)."""
    positives = []
    labeled = []
    with open(pairs_csv, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            a = (int(row['cam_a']), int(row['track_a']))
            b = (int(row['cam_b']), int(row['track_b']))
            label = int(row['label'])
            labeled.append((a, b, label))
            if label == 1:
                positives.append((a, b))
    return positives, labeled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--embeddings', required=True,
                        help='tracklet_embeddings.npy from process_cctv_videos.py')
    parser.add_argument('--metadata', required=True,
                        help='tracklet_metadata.csv (row-aligned with embeddings)')
    parser.add_argument('--pairs', required=True,
                        help='CSV of manually verified pairs (cam_a,track_a,cam_b,track_b,label)')
    parser.add_argument('--threshold', type=float, default=0.75,
                        help='Threshold for the point evaluation')
    parser.add_argument('--output', type=str, default='outputs/cctv/eval_report.json')
    args = parser.parse_args()

    embeddings = np.load(args.embeddings)
    keys = load_tracklet_keys(args.metadata)
    if len(keys) != len(embeddings):
        print(f"ERROR: metadata rows ({len(keys)}) != embeddings ({len(embeddings)})")
        sys.exit(1)

    positives, labeled = load_verified_pairs(args.pairs)
    if not positives:
        print("ERROR: no positive pairs (label=1) in CSV — cannot calibrate")
        sys.exit(1)

    print(f"Tracklets: {len(keys)} | Verified pairs: {len(labeled)} "
          f"({len(positives)} positive)")

    calibration = calibrate_threshold(embeddings, keys, positives)
    print("\nThreshold sweep (best F1 first):")
    for r in sorted(calibration['results'], key=lambda r: -r['f1'])[:5]:
        print(f"  thr={r['threshold']:.3f}  P={r['precision']:.3f}  "
              f"R={r['recall']:.3f}  F1={r['f1']:.3f}")

    best_thr = calibration['best_threshold'] or args.threshold
    point = evaluate_matching(embeddings, keys, positives,
                              threshold=best_thr)
    at_default = evaluate_matching(embeddings, keys, positives,
                                   threshold=args.threshold)

    report = {
        'num_tracklets': len(keys),
        'num_verified_pairs': len(labeled),
        'num_positive_pairs': len(positives),
        'calibration': calibration,
        'evaluation_at_best_threshold': point,
        'evaluation_at_default_threshold': at_default,
        'note': 'Precision/recall measure the pairwise similarity decision '
                'only; end-to-end identity quality also depends on the '
                'association policy in cross_camera.py.',
    }

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(report, f, indent=2)

    print(f"\nBest threshold: {best_thr}")
    print(f"At best threshold -> P={point['precision']:.3f} "
          f"R={point['recall']:.3f} F1={point['f1']:.3f}")
    print(f"Report saved: {args.output}")


if __name__ == '__main__':
    main()
