"""
Re-ID Model Trainer

This module provides training functionality for the Re-ID model using Market-1501 dataset.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Dict
import os
from tqdm import tqdm
import numpy as np
import random
import json

from reid.model import ReIDModel
from reid.dataset import Market1501Dataset, get_train_transforms, get_test_transforms
from reid.sampler import RandomIdentitySampler
from reid.losses import CombinedLoss
from config import Config

class ReIDTrainer:
    """
    Trainer for person re-identification model.
    """
    
    def __init__(
        self,
        model: ReIDModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        config: Optional[Config] = None,
        device: str = None
    ):
        """
        Initialize the trainer.
        
        Args:
            model: ReIDModel to train.
            train_loader: DataLoader for training data.
            val_loader: Optional DataLoader for validation data.
            config: Configuration object.
            device: Device to train on ("cuda" or "cpu"). If None, uses config or auto-detects.
        """
        self.config = config or Config()
        
        # Auto-detect device if not specified
        if device is None:
            device = self.config.training.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            elif device == "cuda" and not torch.cuda.is_available():
                print("CUDA not available, falling back to CPU")
                device = "cpu"
        
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = self.config.training.num_epochs
        self.save_dir = self.config.checkpoint_dir
        
        # Create save directory
        os.makedirs(self.save_dir, exist_ok=True)
        
        # Get number of classes
        dataset = train_loader.dataset
        if hasattr(dataset, 'get_num_classes'):
            self.num_classes = dataset.get_num_classes()
        elif hasattr(dataset, 'dataset'):
            self.num_classes = dataset.dataset.get_num_classes()
        else:
            raise AttributeError("Dataset must have get_num_classes method")
        
        # Update model with classifier if needed
        if not self.model.use_classifier:
            self.model.classifier = nn.Linear(2048, self.num_classes).to(device)
            self.model.use_classifier = True
        
        # Combined loss (CE + triplet)
        self.criterion = CombinedLoss(
            num_classes=self.num_classes,
            ce_weight=self.config.training.ce_weight,
            triplet_weight=self.config.training.triplet_weight,
            label_smoothing=self.config.training.label_smoothing,
            triplet_margin=self.config.training.triplet_margin
        )
        
        # Optimizer with correct learning rate
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.config.training.learning_rate,
            weight_decay=self.config.training.weight_decay
        )
        
        # Learning rate scheduler
        if self.config.training.lr_scheduler == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.training.num_epochs
            )
        elif self.config.training.lr_scheduler == "step":
            self.scheduler = optim.lr_scheduler.MultiStepLR(
                self.optimizer,
                milestones=self.config.training.lr_decay_epochs,
                gamma=self.config.training.lr_decay_rate
            )
        elif self.config.training.lr_scheduler == "plateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                factor=self.config.training.lr_decay_rate,
                patience=10
            )
        else:
            self.scheduler = None
        
        # Training history
        self.history = {
            "train_loss": [],
            "train_ce_loss": [],
            "train_triplet_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "lr": []
        }
        
        self.current_epoch = 0
        
        # Initialize mixed precision training
        self.use_amp = self.config.training.use_amp and self.device == "cuda"
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        
        # Set random seed
        self._set_seed(self.config.training.seed)
    
    def _set_seed(self, seed: int):
        """Set random seed for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        print(f"Random seed set to {seed}")
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            epoch: Current epoch number.
            
        Returns:
            Dictionary with training metrics.
        """
        self.model.train()
        
        total_loss = 0.0
        total_ce_loss = 0.0
        total_triplet_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.num_epochs}")
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass with optional mixed precision
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    features, logits = self.model(images)
                    loss, ce_loss, triplet_loss = self.criterion(logits, features, labels)
                
                # Backward pass with gradient scaling
                self.optimizer.zero_grad()
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                features, logits = self.model(images)
                loss, ce_loss, triplet_loss = self.criterion(logits, features, labels)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            total_ce_loss += ce_loss.item()
            total_triplet_loss += triplet_loss.item()
            _, predicted = torch.max(logits.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "ce": f"{ce_loss.item():.4f}",
                "triplet": f"{triplet_loss.item():.4f}",
                "acc": f"{100.*correct/total:.2f}%"
            })
        
        avg_loss = total_loss / len(self.train_loader)
        avg_ce_loss = total_ce_loss / len(self.train_loader)
        avg_triplet_loss = total_triplet_loss / len(self.train_loader)
        accuracy = 100. * correct / total
        
        return {
            "loss": avg_loss,
            "ce_loss": avg_ce_loss,
            "triplet_loss": avg_triplet_loss,
            "accuracy": accuracy
        }
    
    def validate(self) -> Dict[str, float]:
        """
        Validate the model.
        
        Returns:
            Dictionary with validation metrics.
        """
        if self.val_loader is None:
            return {"loss": 0.0, "accuracy": 0.0}
        
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in self.val_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                features, logits = self.model(images)
                
                # Compute loss
                loss, ce_loss, triplet_loss = self.criterion(logits, features, labels)
                
                # Statistics
                total_loss += loss.item()
                _, predicted = torch.max(logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        avg_loss = total_loss / len(self.val_loader)
        accuracy = 100. * correct / total
        
        return {"loss": avg_loss, "accuracy": accuracy}
    
    def train(self):
        """
        Train the model for all epochs.
        """
        print(f"Training on device: {self.device}")
        print(f"Number of classes: {self.num_classes}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Learning rate: {self.config.training.learning_rate}")
        print(f"Batch size: {self.config.training.batch_size}")
        print(f"P×K sampler: P={self.config.training.p_identities}, K={self.config.training.k_instances}")
        
        best_val_acc = 0.0
        
        for epoch in range(self.num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch(epoch)
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_ce_loss"].append(train_metrics["ce_loss"])
            self.history["train_triplet_loss"].append(train_metrics["triplet_loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["lr"].append(self.optimizer.param_groups[0]["lr"])
            
            # Validate
            val_metrics = self.validate()
            self.history["val_loss"].append(val_metrics["loss"])
            self.history["val_acc"].append(val_metrics["accuracy"])
            
            # Update scheduler
            if self.scheduler is not None:
                if self.config.training.lr_scheduler == "plateau":
                    self.scheduler.step(val_metrics["loss"])
                else:
                    self.scheduler.step()
            
            print(f"\nEpoch {epoch+1}/{self.num_epochs}:")
            print(f"  Train Loss: {train_metrics['loss']:.4f}, CE: {train_metrics['ce_loss']:.4f}, Triplet: {train_metrics['triplet_loss']:.4f}")
            print(f"  Train Acc: {train_metrics['accuracy']:.2f}%, LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            print(f"  Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.2f}%")
            
            # Save best model
            if val_metrics["accuracy"] > best_val_acc:
                best_val_acc = val_metrics["accuracy"]
                self.save_checkpoint("best_model.pth")
                print(f"  Saved best model with val acc: {best_val_acc:.2f}%")
            
            # Save checkpoint at intervals
            if (epoch + 1) % self.config.training.checkpoint_interval == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch+1}.pth")
        
        print("\nTraining completed!")
        print(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    def save_checkpoint(self, filename: str):
        """
        Save model checkpoint.
        
        Args:
            filename: Name of the checkpoint file.
        """
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state_dict": self.scaler.state_dict() if self.scaler else None,
            "history": self.history,
            "num_classes": self.num_classes,
            "current_epoch": self.current_epoch,
            "config": self.config.to_dict()
        }
        torch.save(checkpoint, os.path.join(self.save_dir, filename))
        print(f"Checkpoint saved to {filename}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint and resume training.
        
        Args:
            checkpoint_path: Path to the checkpoint file.
        """
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state
        self.model.load_state_dict(checkpoint["model_state_dict"])
        
        # Load optimizer state
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        # Load scheduler state
        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        # Load scaler state for mixed precision
        if self.scaler and checkpoint.get("scaler_state_dict"):
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        
        # Load training state
        self.history = checkpoint.get("history", self.history)
        self.num_classes = checkpoint.get("num_classes", self.num_classes)
        self.current_epoch = checkpoint.get("current_epoch", 0)
        
        # Load config if available
        if "config" in checkpoint:
            print("Loaded experiment config from checkpoint")
        
        print(f"Resumed from epoch {self.current_epoch}")
        print(f"Checkpoint loaded successfully")
