#!/usr/bin/env python3
"""
ResNet50 CIFAR-100 Training Script
Production-ready, CUDA-enabled, fully functional training pipeline.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-29
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models
import os
import time
import sys
from pathlib import Path
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Training configuration."""
    # Model
    MODEL_NAME = 'resnet50'
    NUM_CLASSES = 100  # CIFAR-100

    # Training
    EPOCHS = 50
    BATCH_SIZE = 128
    LEARNING_RATE = 0.1
    MOMENTUM = 0.9
    WEIGHT_DECAY = 5e-4

    # Data
    DATA_ROOT = './data'
    NUM_WORKERS = 4

    # Checkpoints
    CHECKPOINT_DIR = './checkpoints'
    LOG_DIR = './logs'
    SAVE_FREQUENCY = 5  # Save every 5 epochs

    # Reproducibility
    SEED = 42

    # Device
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# ============================================================================
# REPRODUCIBILITY
# ============================================================================

def set_seed(seed=42):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)


# ============================================================================
# DATA LOADING
# ============================================================================

def get_cifar100_loaders(config):
    """Create CIFAR-100 data loaders with augmentation.

    Returns:
        train_loader, test_loader
    """
    print("="*60)
    print("LOADING CIFAR-100 DATASET")
    print("="*60)

    # Data augmentation for training
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5071, 0.4867, 0.4408],  # CIFAR-100 mean
            std=[0.2675, 0.2565, 0.2761]     # CIFAR-100 std
        ),
    ])

    # No augmentation for testing
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5071, 0.4867, 0.4408],
            std=[0.2675, 0.2565, 0.2761]
        ),
    ])

    # Load datasets
    print(f"Downloading/loading CIFAR-100 to {config.DATA_ROOT}...")
    train_dataset = torchvision.datasets.CIFAR100(
        root=config.DATA_ROOT,
        train=True,
        download=True,
        transform=transform_train
    )

    test_dataset = torchvision.datasets.CIFAR100(
        root=config.DATA_ROOT,
        train=False,
        download=True,
        transform=transform_test
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE == 'cuda' else False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True if config.DEVICE == 'cuda' else False
    )

    print(f"✓ Training samples: {len(train_dataset)}")
    print(f"✓ Test samples: {len(test_dataset)}")
    print(f"✓ Batch size: {config.BATCH_SIZE}")
    print(f"✓ Training batches: {len(train_loader)}")
    print(f"✓ Test batches: {len(test_loader)}")
    print()

    return train_loader, test_loader


# ============================================================================
# MODEL CREATION
# ============================================================================

def create_resnet50_cifar100(num_classes=100, device='cuda'):
    """Create ResNet50 model adapted for CIFAR-100.

    Args:
        num_classes: Number of output classes (100 for CIFAR-100)
        device: Device to place model on

    Returns:
        model: ResNet50 model
    """
    print("="*60)
    print("CREATING RESNET50 MODEL")
    print("="*60)

    # Create ResNet50 from scratch (no pretrained weights)
    model = models.resnet50(weights=None)

    # Adapt for CIFAR-100 (32x32 images instead of 224x224)
    # Replace first conv layer: 7x7 stride 2 -> 3x3 stride 1
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)

    # Remove max pooling (too aggressive for 32x32)
    model.maxpool = nn.Identity()

    # Replace final FC layer for 100 classes
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, num_classes)

    # Move to device
    model = model.to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"✓ Model: ResNet50 (adapted for CIFAR-100)")
    print(f"✓ Input size: 32x32x3")
    print(f"✓ Output classes: {num_classes}")
    print(f"✓ Total parameters: {total_params:,}")
    print(f"✓ Trainable parameters: {trainable_params:,}")
    print(f"✓ Device: {device}")
    print()

    return model


# ============================================================================
# TRAINING
# ============================================================================

def train_epoch(model, train_loader, criterion, optimizer, device, epoch):
    """Train for one epoch.

    Returns:
        avg_loss, accuracy
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    start_time = time.time()

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        # Forward
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # Backward
        loss.backward()
        optimizer.step()

        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        # Progress update every 50 batches
        if (batch_idx + 1) % 50 == 0:
            acc = 100.0 * correct / total
            avg_loss = running_loss / (batch_idx + 1)
            print(f"  Batch [{batch_idx+1}/{len(train_loader)}] | "
                  f"Loss: {avg_loss:.4f} | Acc: {acc:.2f}%")

    epoch_time = time.time() - start_time
    avg_loss = running_loss / len(train_loader)
    accuracy = 100.0 * correct / total

    print(f"  Train Time: {epoch_time:.2f}s | Loss: {avg_loss:.4f} | Acc: {accuracy:.2f}%")

    return avg_loss, accuracy


def validate(model, test_loader, criterion, device):
    """Validate model on test set.

    Returns:
        avg_loss, accuracy
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, targets)

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    avg_loss = running_loss / len(test_loader)
    accuracy = 100.0 * correct / total

    return avg_loss, accuracy


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def main():
    """Main training pipeline."""
    # Configuration
    config = Config()

    # Print header
    print("\n" + "="*60)
    print("RESNET50 CIFAR-100 TRAINING")
    print("="*60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Check CUDA
    print("="*60)
    print("DEVICE CONFIGURATION")
    print("="*60)
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
        print(f"PyTorch version: {torch.__version__}")
    else:
        print("WARNING: CUDA not available! Training will be slow on CPU.")
        response = input("Continue with CPU? (y/n): ")
        if response.lower() != 'y':
            print("Exiting...")
            sys.exit(0)
    print(f"Selected device: {config.DEVICE}")
    print()

    # Set seed
    set_seed(config.SEED)
    print(f"✓ Random seed set to {config.SEED}")
    print()

    # Create directories
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)

    # Load data
    train_loader, test_loader = get_cifar100_loaders(config)

    # Create model
    model = create_resnet50_cifar100(
        num_classes=config.NUM_CLASSES,
        device=config.DEVICE
    )

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=config.LEARNING_RATE,
        momentum=config.MOMENTUM,
        weight_decay=config.WEIGHT_DECAY
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.EPOCHS
    )

    print("="*60)
    print("TRAINING CONFIGURATION")
    print("="*60)
    print(f"Epochs: {config.EPOCHS}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Learning rate: {config.LEARNING_RATE}")
    print(f"Optimizer: SGD (momentum={config.MOMENTUM}, weight_decay={config.WEIGHT_DECAY})")
    print(f"Scheduler: CosineAnnealingLR")
    print(f"Loss: CrossEntropyLoss")
    print()

    # Training history
    history = {
        'epoch': [],
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': [],
        'lr': []
    }

    best_acc = 0.0

    # Training loop
    print("="*60)
    print("STARTING TRAINING")
    print("="*60)
    print()

    for epoch in range(1, config.EPOCHS + 1):
        print(f"Epoch [{epoch}/{config.EPOCHS}]")
        print("-" * 60)

        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, config.DEVICE, epoch
        )

        # Validate
        test_loss, test_acc = validate(model, test_loader, criterion, config.DEVICE)

        # Update scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']

        # Print results
        print(f"  Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
        print(f"  Learning Rate: {current_lr:.6f}")

        # Save history
        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        history['lr'].append(current_lr)

        # Save best model
        if test_acc > best_acc:
            best_acc = test_acc
            best_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'test_acc': test_acc,
                'test_loss': test_loss,
            }
            torch.save(
                best_checkpoint,
                os.path.join(config.CHECKPOINT_DIR, 'best_model.pth')
            )
            print(f"  ✓ Best model saved! (Acc: {best_acc:.2f}%)")

        # Save periodic checkpoint
        if epoch % config.SAVE_FREQUENCY == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'test_acc': test_acc,
                'test_loss': test_loss,
            }
            torch.save(
                checkpoint,
                os.path.join(config.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch}.pth')
            )
            print(f"  ✓ Checkpoint saved (epoch {epoch})")

        print()

    # Save final model
    final_checkpoint = {
        'epoch': config.EPOCHS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'test_acc': test_acc,
        'test_loss': test_loss,
    }
    torch.save(
        final_checkpoint,
        os.path.join(config.CHECKPOINT_DIR, 'final_model.pth')
    )

    # Save training history
    history_file = os.path.join(config.LOG_DIR, 'training_history.txt')
    with open(history_file, 'w') as f:
        f.write("epoch,train_loss,train_acc,test_loss,test_acc,lr\n")
        for i in range(len(history['epoch'])):
            f.write(f"{history['epoch'][i]},"
                   f"{history['train_loss'][i]:.4f},"
                   f"{history['train_acc'][i]:.2f},"
                   f"{history['test_loss'][i]:.4f},"
                   f"{history['test_acc'][i]:.2f},"
                   f"{history['lr'][i]:.6f}\n")

    # Final summary
    print("="*60)
    print("TRAINING COMPLETE")
    print("="*60)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Best test accuracy: {best_acc:.2f}%")
    print(f"Final test accuracy: {test_acc:.2f}%")
    print()
    print("Saved files:")
    print(f"  - {config.CHECKPOINT_DIR}/best_model.pth")
    print(f"  - {config.CHECKPOINT_DIR}/final_model.pth")
    print(f"  - {history_file}")
    print("="*60)
    print()


if __name__ == '__main__':
    main()
