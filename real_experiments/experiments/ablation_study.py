#!/usr/bin/env python3
"""
Ablation Study Experiment for UPSCALE-Aware Pruning.

Tests the contribution of each component:
1. Full method (proxy loss + saliency)
2. Without proxy loss (saliency only)
3. Without saliency (proxy loss only)
4. Without structure (task importance only)
5. Random pruning baseline

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-29
"""

import sys
import os
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent.parent / 'upscale-aware-pruning' / 'src'))

from upscale_aware.trainer import UPSCALEAwareTrainer
from upscale_aware.scalable_layers import replace_layers_with_scalable, get_pruning_mask_from_gamma

# Import configuration
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    Paths, ModelConfig, TrainingConfig, PruningConfig,
    UPSCALEAwareConfig, ExperimentConfig
)


def load_trained_model(device='cuda'):
    """Load the trained ResNet50 model with CIFAR-100 adaptation.

    Returns:
        tuple: (model, baseline_accuracy)
    """
    # Create model architecture
    model = torchvision.models.resnet50(weights=None)

    # CIFAR-100 adaptation
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, ModelConfig.NUM_CLASSES)

    # Load trained weights
    checkpoint = torch.load(Paths.TRAINED_MODEL, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    baseline_acc = checkpoint.get('test_acc', ModelConfig.BASELINE_ACCURACY)

    return model, baseline_acc


def get_cifar100_dataloaders():
    """Get CIFAR-100 train and test dataloaders.

    Returns:
        tuple: (train_loader, test_loader)
    """
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=TrainingConfig.CIFAR100_MEAN,
            std=TrainingConfig.CIFAR100_STD
        )
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=TrainingConfig.CIFAR100_MEAN,
            std=TrainingConfig.CIFAR100_STD
        )
    ])

    train_dataset = torchvision.datasets.CIFAR100(
        root=str(Paths.CIFAR100_ROOT),
        train=True,
        download=False,
        transform=transform_train
    )

    test_dataset = torchvision.datasets.CIFAR100(
        root=str(Paths.CIFAR100_ROOT),
        train=False,
        download=False,
        transform=transform_test
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=TrainingConfig.BATCH_SIZE,
        shuffle=True,
        num_workers=TrainingConfig.NUM_WORKERS,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=TrainingConfig.BATCH_SIZE,
        shuffle=False,
        num_workers=TrainingConfig.NUM_WORKERS,
        pin_memory=True
    )

    return train_loader, test_loader


def evaluate_model(model, test_loader, device='cuda'):
    """Evaluate model accuracy on test set.

    Args:
        model: PyTorch model
        test_loader: Test data loader
        device: Device to run on

    Returns:
        float: Test accuracy percentage
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, targets in test_loader:
            images, targets = images.to(device), targets.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    accuracy = 100.0 * correct / total
    return accuracy


def fine_tune_model(model, train_loader, test_loader, device='cuda', epochs=None):
    """Fine-tune pruned model.

    Args:
        model: Pruned model
        train_loader: Training data loader
        test_loader: Test data loader
        device: Device to run on
        epochs: Number of fine-tuning epochs

    Returns:
        tuple: (model, final_accuracy)
    """
    if epochs is None:
        epochs = PruningConfig.FINE_TUNE_EPOCHS

    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=PruningConfig.FINE_TUNE_LR,
        momentum=0.9,
        weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    for epoch in range(epochs):
        model.train()
        for batch_idx, (images, targets) in enumerate(train_loader):
            images, targets = images.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

        scheduler.step()

    # Final evaluation
    final_acc = evaluate_model(model, test_loader, device)

    return model, final_acc


def apply_full_upscale_aware_pruning(
    model,
    train_loader,
    test_loader,
    pruning_ratio,
    device='cuda'
):
    """Apply full UPSCALE-Aware pruning (proxy loss + saliency).

    Args:
        model: Model to prune
        train_loader: Training data loader
        test_loader: Test data loader
        pruning_ratio: Ratio of channels to prune
        device: Device to run on

    Returns:
        tuple: (pruned_model, acc_after_pruning, acc_after_finetuning)
    """
    # Replace with scalable layers
    model = replace_layers_with_scalable(model)
    model = model.to(device)

    # Create config with FULL method (proxy + saliency)
    config = {
        'learning_rate': TrainingConfig.LEARNING_RATE,
        'lambda_proxy': UPSCALEAwareConfig.LAMBDA_PROXY,  # Enable proxy loss
        'lambda_saliency': UPSCALEAwareConfig.LAMBDA_SALIENCY,  # Enable saliency
        'temperature': UPSCALEAwareConfig.TEMPERATURE,
        'pruning_ratio': pruning_ratio,
        'num_epochs': 1,  # Just learn importance scores
        'device': device
    }

    # Train with UPSCALE-Aware losses
    trainer = UPSCALEAwareTrainer(model, train_loader, config)
    trainer.train()

    # Extract learned importance and prune
    pruning_masks = get_pruning_mask_from_gamma(model, pruning_ratio)

    # Apply pruning masks
    for name, module in model.named_modules():
        if hasattr(module, 'gamma_raw') and name in pruning_masks:
            mask = pruning_masks[name]
            # Zero out pruned channels
            with torch.no_grad():
                module.weight.data *= mask.view(-1, 1, 1, 1)

    # Evaluate before fine-tuning
    acc_before_ft = evaluate_model(model, test_loader, device)

    # Fine-tune
    model, acc_after_ft = fine_tune_model(model, train_loader, test_loader, device)

    return model, acc_before_ft, acc_after_ft


def apply_no_proxy_loss_pruning(
    model,
    train_loader,
    test_loader,
    pruning_ratio,
    device='cuda'
):
    """Apply UPSCALE-Aware pruning WITHOUT proxy loss (saliency only).

    Args:
        model: Model to prune
        train_loader: Training data loader
        test_loader: Test data loader
        pruning_ratio: Ratio of channels to prune
        device: Device to run on

    Returns:
        tuple: (pruned_model, acc_after_pruning, acc_after_finetuning)
    """
    # Replace with scalable layers
    model = replace_layers_with_scalable(model)
    model = model.to(device)

    # Create config WITHOUT proxy loss
    config = {
        'learning_rate': TrainingConfig.LEARNING_RATE,
        'lambda_proxy': 0.0,  # DISABLE proxy loss
        'lambda_saliency': UPSCALEAwareConfig.LAMBDA_SALIENCY,  # Enable saliency
        'temperature': UPSCALEAwareConfig.TEMPERATURE,
        'pruning_ratio': pruning_ratio,
        'num_epochs': 1,
        'device': device
    }

    # Train with saliency only
    trainer = UPSCALEAwareTrainer(model, train_loader, config)
    trainer.train()

    # Extract learned importance and prune
    pruning_masks = get_pruning_mask_from_gamma(model, pruning_ratio)

    # Apply pruning masks
    for name, module in model.named_modules():
        if hasattr(module, 'gamma_raw') and name in pruning_masks:
            mask = pruning_masks[name]
            with torch.no_grad():
                module.weight.data *= mask.view(-1, 1, 1, 1)

    # Evaluate before fine-tuning
    acc_before_ft = evaluate_model(model, test_loader, device)

    # Fine-tune
    model, acc_after_ft = fine_tune_model(model, train_loader, test_loader, device)

    return model, acc_before_ft, acc_after_ft


def apply_no_saliency_pruning(
    model,
    train_loader,
    test_loader,
    pruning_ratio,
    device='cuda'
):
    """Apply UPSCALE-Aware pruning WITHOUT saliency (proxy loss only).

    Args:
        model: Model to prune
        train_loader: Training data loader
        test_loader: Test data loader
        pruning_ratio: Ratio of channels to prune
        device: Device to run on

    Returns:
        tuple: (pruned_model, acc_after_pruning, acc_after_finetuning)
    """
    # Replace with scalable layers
    model = replace_layers_with_scalable(model)
    model = model.to(device)

    # Create config WITHOUT saliency
    config = {
        'learning_rate': TrainingConfig.LEARNING_RATE,
        'lambda_proxy': UPSCALEAwareConfig.LAMBDA_PROXY,  # Enable proxy loss
        'lambda_saliency': 0.0,  # DISABLE saliency
        'temperature': UPSCALEAwareConfig.TEMPERATURE,
        'pruning_ratio': pruning_ratio,
        'num_epochs': 1,
        'device': device
    }

    # Train with proxy loss only
    trainer = UPSCALEAwareTrainer(model, train_loader, config)
    trainer.train()

    # Extract learned importance and prune
    pruning_masks = get_pruning_mask_from_gamma(model, pruning_ratio)

    # Apply pruning masks
    for name, module in model.named_modules():
        if hasattr(module, 'gamma_raw') and name in pruning_masks:
            mask = pruning_masks[name]
            with torch.no_grad():
                module.weight.data *= mask.view(-1, 1, 1, 1)

    # Evaluate before fine-tuning
    acc_before_ft = evaluate_model(model, test_loader, device)

    # Fine-tune
    model, acc_after_ft = fine_tune_model(model, train_loader, test_loader, device)

    return model, acc_before_ft, acc_after_ft


def apply_task_only_pruning(
    model,
    train_loader,
    test_loader,
    pruning_ratio,
    device='cuda'
):
    """Apply pruning with task importance only (no structure awareness).

    Args:
        model: Model to prune
        train_loader: Training data loader
        test_loader: Test data loader
        pruning_ratio: Ratio of channels to prune
        device: Device to run on

    Returns:
        tuple: (pruned_model, acc_after_pruning, acc_after_finetuning)
    """
    # Replace with scalable layers
    model = replace_layers_with_scalable(model)
    model = model.to(device)

    # Create config with NO structure awareness
    config = {
        'learning_rate': TrainingConfig.LEARNING_RATE,
        'lambda_proxy': 0.0,  # DISABLE proxy loss
        'lambda_saliency': 0.0,  # DISABLE saliency
        'temperature': UPSCALEAwareConfig.TEMPERATURE,
        'pruning_ratio': pruning_ratio,
        'num_epochs': 1,
        'device': device
    }

    # Train with task loss only
    trainer = UPSCALEAwareTrainer(model, train_loader, config)
    trainer.train()

    # Extract learned importance and prune
    pruning_masks = get_pruning_mask_from_gamma(model, pruning_ratio)

    # Apply pruning masks
    for name, module in model.named_modules():
        if hasattr(module, 'gamma_raw') and name in pruning_masks:
            mask = pruning_masks[name]
            with torch.no_grad():
                module.weight.data *= mask.view(-1, 1, 1, 1)

    # Evaluate before fine-tuning
    acc_before_ft = evaluate_model(model, test_loader, device)

    # Fine-tune
    model, acc_after_ft = fine_tune_model(model, train_loader, test_loader, device)

    return model, acc_before_ft, acc_after_ft


def apply_random_pruning(
    model,
    train_loader,
    test_loader,
    pruning_ratio,
    device='cuda'
):
    """Apply random pruning baseline.

    Args:
        model: Model to prune
        train_loader: Training data loader
        test_loader: Test data loader
        pruning_ratio: Ratio of channels to prune
        device: Device to run on

    Returns:
        tuple: (pruned_model, acc_after_pruning, acc_after_finetuning)
    """
    model = model.to(device)

    # Random pruning
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            n_channels = module.out_channels
            n_to_keep = int(n_channels * (1 - pruning_ratio))

            # Random selection
            indices = torch.randperm(n_channels)[:n_to_keep]
            mask = torch.zeros(n_channels, device=device)
            mask[indices] = 1.0

            # Apply mask
            with torch.no_grad():
                module.weight.data *= mask.view(-1, 1, 1, 1)

    # Evaluate before fine-tuning
    acc_before_ft = evaluate_model(model, test_loader, device)

    # Fine-tune
    model, acc_after_ft = fine_tune_model(model, train_loader, test_loader, device)

    return model, acc_before_ft, acc_after_ft


def run_ablation_study():
    """Run ablation study comparing different components.

    Tests:
    1. Full method (proxy + saliency)
    2. No proxy loss (saliency only)
    3. No saliency (proxy only)
    4. Task importance only
    5. Random pruning
    """
    print("="*60)
    print("ABLATION STUDY EXPERIMENT")
    print("="*60)
    print()

    device = ExperimentConfig.DEVICE

    # Check CUDA
    if device == 'cuda' and not torch.cuda.is_available():
        print("❌ CUDA not available, using CPU")
        device = 'cpu'
    else:
        print(f"✅ Using device: {device}")
        if device == 'cuda':
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
    print()

    # Load data
    print("Loading CIFAR-100 dataset...")
    train_loader, test_loader = get_cifar100_dataloaders()
    print(f"✅ Train samples: {len(train_loader.dataset)}")
    print(f"✅ Test samples: {len(test_loader.dataset)}")
    print()

    # Experiment configurations
    variants = [
        ('Full UPSCALE-Aware', apply_full_upscale_aware_pruning),
        ('No Proxy Loss', apply_no_proxy_loss_pruning),
        ('No Saliency', apply_no_saliency_pruning),
        ('Task Only', apply_task_only_pruning),
        ('Random', apply_random_pruning)
    ]

    # Results storage
    results = {}

    # Run experiments for each pruning ratio
    for ratio in PruningConfig.PRUNING_RATIOS:
        print(f"\n{'='*60}")
        print(f"PRUNING RATIO: {ratio:.1%}")
        print(f"{'='*60}\n")

        results[ratio] = {}

        for variant_name, pruning_fn in variants:
            print(f"\nTesting: {variant_name}")
            print("-" * 40)

            variant_results = {
                'acc_before_ft': [],
                'acc_after_ft': []
            }

            # Multiple runs for statistical significance
            for run in range(ExperimentConfig.NUM_RUNS):
                print(f"  Run {run+1}/{ExperimentConfig.NUM_RUNS}...", end=' ')

                # Load fresh model
                model, baseline_acc = load_trained_model(device)

                # Apply pruning variant
                _, acc_before, acc_after = pruning_fn(
                    model, train_loader, test_loader, ratio, device
                )

                variant_results['acc_before_ft'].append(acc_before)
                variant_results['acc_after_ft'].append(acc_after)

                print(f"Before: {acc_before:.2f}%, After: {acc_after:.2f}%")

            # Compute statistics
            results[ratio][variant_name] = {
                'acc_before_ft_mean': np.mean(variant_results['acc_before_ft']),
                'acc_before_ft_std': np.std(variant_results['acc_before_ft']),
                'acc_after_ft_mean': np.mean(variant_results['acc_after_ft']),
                'acc_after_ft_std': np.std(variant_results['acc_after_ft']),
                'all_runs': variant_results
            }

            print(f"  Summary: {results[ratio][variant_name]['acc_after_ft_mean']:.2f}% "
                  f"± {results[ratio][variant_name]['acc_after_ft_std']:.2f}%")

    # Save results
    output_file = Paths.EXPERIMENT_RESULTS / 'ablation_study_results.json'
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("ABLATION STUDY COMPLETE")
    print(f"Results saved to: {output_file}")
    print(f"{'='*60}")

    return results


if __name__ == '__main__':
    run_ablation_study()
