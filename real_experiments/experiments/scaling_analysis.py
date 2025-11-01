#!/usr/bin/env python3
"""
Scaling Analysis Experiment for UPSCALE-Aware Pruning.

Analyzes how the method scales across:
1. Different model architectures (ResNet18, ResNet34, ResNet50)
2. Different pruning ratios (0.1 to 0.9)
3. Different dataset sizes

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-29
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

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


def create_model(architecture='resnet50', num_classes=100, device='cuda'):
    """Create model with specified architecture.

    Args:
        architecture: Model architecture name
        num_classes: Number of output classes
        device: Device to place model on

    Returns:
        nn.Module: Created model
    """
    if architecture == 'resnet18':
        model = torchvision.models.resnet18(weights=None)
    elif architecture == 'resnet34':
        model = torchvision.models.resnet34(weights=None)
    elif architecture == 'resnet50':
        model = torchvision.models.resnet50(weights=None)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    # CIFAR-100 adaptation
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    model = model.to(device)
    return model


def get_cifar100_dataloaders(subset_size=None):
    """Get CIFAR-100 train and test dataloaders.

    Args:
        subset_size: If specified, use only subset_size samples for training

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

    # Create subset if requested
    if subset_size is not None and subset_size < len(train_dataset):
        indices = torch.randperm(len(train_dataset))[:subset_size].tolist()
        train_dataset = Subset(train_dataset, indices)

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


def count_parameters(model):
    """Count total and trainable parameters in model.

    Args:
        model: PyTorch model

    Returns:
        tuple: (total_params, trainable_params)
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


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


def apply_upscale_aware_pruning(
    model,
    train_loader,
    test_loader,
    pruning_ratio,
    device='cuda'
):
    """Apply UPSCALE-Aware pruning.

    Args:
        model: Model to prune
        train_loader: Training data loader
        test_loader: Test data loader
        pruning_ratio: Ratio of channels to prune
        device: Device to run on

    Returns:
        dict: Results including timing and parameter counts
    """
    start_time = time.time()

    # Count parameters before pruning
    params_before, _ = count_parameters(model)

    # Replace with scalable layers
    model = replace_layers_with_scalable(model)
    model = model.to(device)

    # Create config
    config = {
        'learning_rate': TrainingConfig.LEARNING_RATE,
        'lambda_proxy': UPSCALEAwareConfig.LAMBDA_PROXY,
        'lambda_saliency': UPSCALEAwareConfig.LAMBDA_SALIENCY,
        'temperature': UPSCALEAwareConfig.TEMPERATURE,
        'pruning_ratio': pruning_ratio,
        'num_epochs': 1,
        'device': device
    }

    # Train with UPSCALE-Aware losses
    train_start = time.time()
    trainer = UPSCALEAwareTrainer(model, train_loader, config)
    trainer.train()
    train_time = time.time() - train_start

    # Extract learned importance and prune
    prune_start = time.time()
    pruning_masks = get_pruning_mask_from_gamma(model, pruning_ratio)

    # Apply pruning masks
    for name, module in model.named_modules():
        if hasattr(module, 'gamma_raw') and name in pruning_masks:
            mask = pruning_masks[name]
            with torch.no_grad():
                module.weight.data *= mask.view(-1, 1, 1, 1)

    prune_time = time.time() - prune_start

    # Count parameters after pruning
    params_after, _ = count_parameters(model)

    # Evaluate before fine-tuning
    acc_before_ft = evaluate_model(model, test_loader, device)

    # Fine-tune
    ft_start = time.time()
    model, acc_after_ft = fine_tune_model(model, train_loader, test_loader, device)
    ft_time = time.time() - ft_start

    total_time = time.time() - start_time

    return {
        'acc_before_ft': acc_before_ft,
        'acc_after_ft': acc_after_ft,
        'params_before': params_before,
        'params_after': params_after,
        'param_reduction': (params_before - params_after) / params_before,
        'train_time': train_time,
        'prune_time': prune_time,
        'finetune_time': ft_time,
        'total_time': total_time
    }


def run_architecture_scaling():
    """Test scaling across different architectures."""
    print("\n" + "="*60)
    print("ARCHITECTURE SCALING ANALYSIS")
    print("="*60 + "\n")

    device = ExperimentConfig.DEVICE
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    # Architectures to test
    architectures = ['resnet18', 'resnet34', 'resnet50']
    pruning_ratio = 0.5  # Fixed pruning ratio

    results = {}

    # Load data once
    train_loader, test_loader = get_cifar100_dataloaders()

    for arch in architectures:
        print(f"\nTesting: {arch.upper()}")
        print("-" * 40)

        arch_results = []

        for run in range(ExperimentConfig.NUM_RUNS):
            print(f"  Run {run+1}/{ExperimentConfig.NUM_RUNS}...", end=' ')

            # Create model
            model = create_model(arch, ModelConfig.NUM_CLASSES, device)

            # Apply pruning
            run_result = apply_upscale_aware_pruning(
                model, train_loader, test_loader, pruning_ratio, device
            )

            arch_results.append(run_result)
            print(f"Acc: {run_result['acc_after_ft']:.2f}%, "
                  f"Time: {run_result['total_time']:.1f}s, "
                  f"Params: {run_result['params_after']/1e6:.2f}M")

        # Aggregate results
        results[arch] = {
            'acc_mean': np.mean([r['acc_after_ft'] for r in arch_results]),
            'acc_std': np.std([r['acc_after_ft'] for r in arch_results]),
            'time_mean': np.mean([r['total_time'] for r in arch_results]),
            'params_before_mean': np.mean([r['params_before'] for r in arch_results]),
            'params_after_mean': np.mean([r['params_after'] for r in arch_results]),
            'param_reduction_mean': np.mean([r['param_reduction'] for r in arch_results]),
            'all_runs': arch_results
        }

        print(f"  Summary: {results[arch]['acc_mean']:.2f}% ± {results[arch]['acc_std']:.2f}%")
        print(f"  Params: {results[arch]['params_after_mean']/1e6:.2f}M "
              f"({results[arch]['param_reduction_mean']*100:.1f}% reduction)")

    return results


def run_ratio_scaling():
    """Test scaling across different pruning ratios."""
    print("\n" + "="*60)
    print("PRUNING RATIO SCALING ANALYSIS")
    print("="*60 + "\n")

    device = ExperimentConfig.DEVICE
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    # Pruning ratios to test (from 10% to 90%)
    pruning_ratios = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    architecture = 'resnet50'  # Fixed architecture

    results = {}

    # Load data once
    train_loader, test_loader = get_cifar100_dataloaders()

    for ratio in pruning_ratios:
        print(f"\nTesting Pruning Ratio: {ratio:.1%}")
        print("-" * 40)

        ratio_results = []

        for run in range(ExperimentConfig.NUM_RUNS):
            print(f"  Run {run+1}/{ExperimentConfig.NUM_RUNS}...", end=' ')

            # Create model
            model = create_model(architecture, ModelConfig.NUM_CLASSES, device)

            # Apply pruning
            run_result = apply_upscale_aware_pruning(
                model, train_loader, test_loader, ratio, device
            )

            ratio_results.append(run_result)
            print(f"Acc: {run_result['acc_after_ft']:.2f}%, "
                  f"Params: {run_result['param_reduction']*100:.1f}% reduced")

        # Aggregate results
        results[ratio] = {
            'acc_mean': np.mean([r['acc_after_ft'] for r in ratio_results]),
            'acc_std': np.std([r['acc_after_ft'] for r in ratio_results]),
            'param_reduction_mean': np.mean([r['param_reduction'] for r in ratio_results]),
            'time_mean': np.mean([r['total_time'] for r in ratio_results]),
            'all_runs': ratio_results
        }

        print(f"  Summary: {results[ratio]['acc_mean']:.2f}% ± {results[ratio]['acc_std']:.2f}%")
        print(f"  Param Reduction: {results[ratio]['param_reduction_mean']*100:.1f}%")

    return results


def run_dataset_size_scaling():
    """Test scaling across different dataset sizes."""
    print("\n" + "="*60)
    print("DATASET SIZE SCALING ANALYSIS")
    print("="*60 + "\n")

    device = ExperimentConfig.DEVICE
    if device == 'cuda' and not torch.cuda.is_available():
        device = 'cpu'

    # Dataset sizes to test
    dataset_sizes = [5000, 10000, 25000, 50000]  # Full is 50000
    architecture = 'resnet50'
    pruning_ratio = 0.5

    results = {}

    # Get full test loader once
    _, test_loader = get_cifar100_dataloaders()

    for size in dataset_sizes:
        print(f"\nTesting Dataset Size: {size} samples")
        print("-" * 40)

        size_results = []

        for run in range(ExperimentConfig.NUM_RUNS):
            print(f"  Run {run+1}/{ExperimentConfig.NUM_RUNS}...", end=' ')

            # Create model
            model = create_model(architecture, ModelConfig.NUM_CLASSES, device)

            # Get subset of training data
            train_loader, _ = get_cifar100_dataloaders(subset_size=size)

            # Apply pruning
            run_result = apply_upscale_aware_pruning(
                model, train_loader, test_loader, pruning_ratio, device
            )

            size_results.append(run_result)
            print(f"Acc: {run_result['acc_after_ft']:.2f}%, "
                  f"Time: {run_result['total_time']:.1f}s")

        # Aggregate results
        results[size] = {
            'acc_mean': np.mean([r['acc_after_ft'] for r in size_results]),
            'acc_std': np.std([r['acc_after_ft'] for r in size_results]),
            'time_mean': np.mean([r['total_time'] for r in size_results]),
            'all_runs': size_results
        }

        print(f"  Summary: {results[size]['acc_mean']:.2f}% ± {results[size]['acc_std']:.2f}%")
        print(f"  Time: {results[size]['time_mean']:.1f}s")

    return results


def run_scaling_analysis():
    """Run complete scaling analysis."""
    print("="*60)
    print("SCALING ANALYSIS EXPERIMENT")
    print("="*60)

    # Run all scaling analyses
    results = {
        'architecture_scaling': run_architecture_scaling(),
        'ratio_scaling': run_ratio_scaling(),
        'dataset_size_scaling': run_dataset_size_scaling()
    }

    # Save results
    output_file = Paths.EXPERIMENT_RESULTS / 'scaling_analysis_results.json'
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}")
    print("SCALING ANALYSIS COMPLETE")
    print(f"Results saved to: {output_file}")
    print(f"{'='*60}")

    return results


if __name__ == '__main__':
    run_scaling_analysis()
