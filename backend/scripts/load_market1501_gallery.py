"""
Load Market-1501 images into the gallery database (PostgreSQL or SQLite).

Market-1501 images are already person crops, so no detection step is needed:
each image is embedded directly with the Re-ID model and stored with its
person_id / camera_id parsed from the filename.

Usage (from repo root):
    source evn/bin/activate
    export REID_DATABASE_URL="postgresql+psycopg2://postgres:123456@localhost:5432/fast_api"
    python backend/scripts/load_market1501_gallery.py --split query --limit 500
    python backend/scripts/load_market1501_gallery.py --split gallery
"""

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from config import Config
from app.database import get_db


def parse_market1501_filename(name: str):
    """Parse '0002_c1s1_000451_01.jpg' -> (person_id=2, camera_id=1)."""
    base = os.path.splitext(os.path.basename(name))[0]
    parts = base.split('_')
    if len(parts) < 2:
        return None, None
    try:
        person_id = int(parts[0])
    except ValueError:
        return None, None
    cam = parts[1]
    if cam.startswith('c') and len(cam) > 1 and cam[1].isdigit():
        return person_id, int(cam[1])
    return person_id, None


def collect_images(root: str, split: str):
    split_dir = {
        'train': 'bounding_box_train',
        'query': 'query',
        'gallery': 'bounding_box_test',
    }[split]
    folder = os.path.join(root, split_dir)
    exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    files = []
    for dirpath, _, names in os.walk(folder):
        for n in sorted(names):
            if os.path.splitext(n)[1].lower() in exts:
                files.append(os.path.join(dirpath, n))
    return files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['train', 'query', 'gallery'],
                        default='gallery')
    parser.add_argument('--limit', type=int, default=0,
                        help='Max images to load (0 = all)')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Checkpoint path (default: checkpoints/*.pth if present)')
    parser.add_argument('--clear', action='store_true',
                        help='Clear gallery before loading')
    args = parser.parse_args()

    config = Config()
    root = config.data.dataset_root
    if not os.path.isdir(root):
        print(f"ERROR: dataset root not found: {root}")
        sys.exit(1)

    files = collect_images(root, args.split)
    if args.limit:
        files = files[:args.limit]
    print(f"Found {len(files)} images in split '{args.split}'")
    if not files:
        sys.exit(0)

    # Load model
    from reid.extract_embeddings import load_model_from_checkpoint
    from reid.model import ReIDModel

    device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
    ckpt = args.checkpoint
    if ckpt is None:
        ckpt_dir = config.checkpoint_dir
        pths = [f for f in os.listdir(ckpt_dir) if f.endswith('.pth')] \
            if os.path.isdir(ckpt_dir) else []
        ckpt = os.path.join(ckpt_dir, sorted(pths)[0]) if pths else None

    if ckpt and os.path.exists(ckpt):
        print(f"Loading checkpoint: {ckpt}")
        model = load_model_from_checkpoint(ckpt, config, device=device)
    else:
        print("No checkpoint found — using ImageNet-pretrained backbone "
              "(features are generic, NOT Re-ID trained).")
        model = ReIDModel(
            num_classes=config.data.num_train_identities,
            feature_dim=config.model.feature_dim,
            pretrained=config.model.pretrained,
            normalize=config.model.normalize_features,
            use_classifier=False,
            last_stride=config.model.last_stride,
        ).to(device).eval()

    db = get_db()
    if args.clear:
        db.clear_gallery()
        print("Gallery cleared.")

    total = 0
    skipped = 0
    for start in range(0, len(files), args.batch_size):
        batch_files = files[start:start + args.batch_size]
        images, metas = [], []
        for path in batch_files:
            img = cv2.imread(path)
            if img is None:
                skipped += 1
                continue
            pid, cam = parse_market1501_filename(path)
            if pid == -1:  # junk image
                skipped += 1
                continue
            images.append(img)
            metas.append((path, pid, cam))
        if not images:
            continue

        feats = model.extract_batch(images)  # (B, 2048), L2-normalized
        for feat, (path, pid, cam) in zip(feats, metas):
            db.add_gallery_image(
                filename=os.path.relpath(path, root),
                features=feat.astype(np.float32).tobytes(),
                person_id=pid,
                camera_id=cam,
                quality='good',
            )
            total += 1
        print(f"  loaded {total}/{len(files)} (skipped {skipped})")

    print(f"\nDone. Gallery size: {db.get_gallery_count()} "
          f"(loaded {total}, skipped {skipped})")
    print(f"DB engine: {db.engine.url.render_as_string(hide_password=True)}")


if __name__ == '__main__':
    main()
