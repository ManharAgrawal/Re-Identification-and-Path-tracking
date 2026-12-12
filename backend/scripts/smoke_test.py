"""
One-epoch smoke test for training pipeline.

This script runs a minimal training test to verify the pipeline works correctly
without requiring a full training run.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
from torch.utils.data import DataLoader, Subset
from reid.model import ReIDModel
from reid.dataset import Market1501Dataset, get_train_transforms
from reid.sampler import RandomIdentitySampler
from reid.losses import CombinedLoss
from reid.train import ReIDTrainer
from config import Config


def run_smoke_test():
    """Run a one-epoch smoke test with a small dataset subset."""
    print("=" * 60)
    print("Running smoke test (1 epoch, small subset)")
    print("=" * 60)
    
    # Load config
    config = Config()
    
    # Override for smoke test
    config.training.num_epochs = 1
    config.training.batch_size = 8  # Small batch for smoke test
    config.training.p_identities = 4  # Small P for smoke test
    config.training.k_instances = 2  # Small K for smoke test
    config.training.use_amp = False  # Disable AMP for CPU compatibility
    
    # Check if dataset exists
    dataset_root = config.data.dataset_root
    if not os.path.exists(dataset_root):
        print(f"ERROR: Dataset not found at {dataset_root}")
        print("Please download the Market-1501 dataset first.")
        return False
    
    print(f"\nLoading dataset from: {dataset_root}")
    
    # Load training dataset
    try:
        train_dataset = Market1501Dataset(
            root_dir=dataset_root,
            transform=get_train_transforms(),
            mode="train",
            verify_counts=False  # Skip verification for smoke test
        )
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return False
    
    # Use a small subset for smoke test (first 100 images)
    subset_size = min(100, len(train_dataset))
    train_subset = Subset(train_dataset, list(range(subset_size)))
    print(f"Using subset of {subset_size} images for smoke test")
    
    # Create sampler with small P×K
    # For smoke test, we need to ensure we have enough identities
    num_identities = len(set([train_dataset.labels[i] for i in range(subset_size)]))
    config.training.p_identities = min(4, num_identities)
    config.training.k_instances = 2
    
    print(f"Adjusted P×K to {config.training.p_identities}×{config.training.k_instances}")
    
    # Create sampler
    sampler = RandomIdentitySampler(
        train_dataset,
        batch_size=config.training.batch_size,
        num_instances=config.training.k_instances
    )
    
    # Create dataloader
    train_loader = DataLoader(
        train_subset,
        batch_sampler=sampler,  # sampler yields full P×K batches
        num_workers=0,  # Use 0 for smoke test to avoid multiprocessing issues
        pin_memory=False
    )
    
    print(f"DataLoader created with {len(train_loader)} batches")
    
    # Create model
    print("\nCreating model...")
    model = ReIDModel(
        num_classes=num_identities,
        pretrained=False,  # Don't download weights for smoke test
        use_classifier=True
    )
    
    # Create trainer
    print("Creating trainer...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    trainer = ReIDTrainer(
        model=model,
        train_loader=train_loader,
        config=config,
        device=device
    )
    
    # Run training for 1 epoch
    print("\n" + "=" * 60)
    print("Starting training (1 epoch)")
    print("=" * 60)
    
    try:
        trainer.train()
        print("\n" + "=" * 60)
        print("Smoke test PASSED!")
        print("=" * 60)
        return True
    except Exception as e:
        print(f"\nERROR during training: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_smoke_test()
    sys.exit(0 if success else 1)
