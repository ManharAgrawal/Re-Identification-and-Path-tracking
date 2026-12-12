"""
Train the Re-ID model on Market-1501 (CLI wrapper around ReIDTrainer).

Usage (from repo root):
    source evn/bin/activate
    python backend/scripts/train_reid.py --epochs 120
    python backend/scripts/train_reid.py --epochs 2 --limit 2000   # quick test

The best checkpoint is written to checkpoints/best_model.pth (config.checkpoint_dir).
After training, reload the gallery embeddings — they must match the checkpoint.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import torch
from torch.utils.data import DataLoader, Subset

from reid.model import ReIDModel
from reid.dataset import Market1501Dataset, get_train_transforms, get_test_transforms
from reid.sampler import RandomIdentitySampler
from reid.train import ReIDTrainer
from config import Config


def main():
    parser = argparse.ArgumentParser(description="Train Re-ID model on Market-1501")
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of epochs (default: config value, 120)')
    parser.add_argument('--batch-size', type=int, default=None)
    parser.add_argument('--lr', type=float, default=None)
    parser.add_argument('--limit', type=int, default=0,
                        help='Use only first N training images (smoke testing)')
    parser.add_argument('--p', type=int, default=None, help='P identities per batch')
    parser.add_argument('--k', type=int, default=None, help='K instances per identity')
    parser.add_argument('--cpu', action='store_true', help='Force CPU training')
    args = parser.parse_args()

    config = Config()
    if args.epochs:
        config.training.num_epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.lr:
        config.training.learning_rate = args.lr
    if args.p:
        config.training.p_identities = args.p
    if args.k:
        config.training.k_instances = args.k
    if args.cpu:
        config.training.device = 'cpu'
    config.training.use_amp = False if args.cpu else config.training.use_amp

    dataset_root = config.data.dataset_root
    if not os.path.isdir(dataset_root):
        print(f"ERROR: dataset not found at {dataset_root}")
        sys.exit(1)

    print(f"Dataset: {dataset_root}")
    train_dataset = Market1501Dataset(
        root_dir=dataset_root,
        transform=get_train_transforms(),
        mode='train',
        verify_counts=False,
    )
    if args.limit and args.limit < len(train_dataset):
        train_dataset = Subset(train_dataset, list(range(args.limit)))
        print(f"Using subset of {args.limit} images")

    sampler = RandomIdentitySampler(
        train_dataset,
        batch_size=config.training.batch_size,
        num_instances=config.training.k_instances,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,  # sampler yields full P×K batches
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory and not args.cpu,
    )

    # Small val holdout (last 5% of images) for best-model selection.
    n = len(train_dataset)
    val_size = max(1, int(0.05 * n))
    val_ds = Subset(train_dataset, list(range(n - val_size, n)))

    val_loader = DataLoader(
        val_ds,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=False,
    )

    model = ReIDModel(
        num_classes=751,
        feature_dim=config.model.feature_dim,
        pretrained=config.model.pretrained,
        normalize=config.model.normalize_features,
        use_classifier=True,
        last_stride=config.model.last_stride,
    )

    trainer = ReIDTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
    )
    trainer.train()
    print(f"\nDone. Checkpoints in: {config.checkpoint_dir}")
    print("Next: reload gallery embeddings so they match this checkpoint "
          "(load_market1501_gallery.py picks up checkpoints/*.pth automatically).")


if __name__ == '__main__':
    main()
