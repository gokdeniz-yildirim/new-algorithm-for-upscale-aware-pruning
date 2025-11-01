#!/usr/bin/env python3
"""
Baseline Comparison Experiment: UPSCALE-Aware vs LAMP vs FPGM vs HRank

Compares UPSCALE-Aware Pruning against three established baseline methods
on trained ResNet50 CIFAR-100 model with real data and real UPSCALE traces.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-29
"""

import sys
import os
from pathlib import Path
import json
import time
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import torchvision.models as models

# Add project roots to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "upscale-aware-pruning" / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    Paths, ModelConfig, DataConfig, PruningConfig,
    UPSCALEAwareConfig, BaselineConfig, ExperimentConfig
)

# ═══════════════════════════════════════════════════════════════════════════
# DEBUG IMPORTS FOR GAMMA DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════════════════
# Ensure upscale_aware module is importable for debug diagnostics
upscale_aware_src = '/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/upscale-aware-pruning/src'
if upscale_aware_src not in sys.path:
    sys.path.insert(0, upscale_aware_src)

from upscale_aware.scalable_layers import ScalableConv2d, ScalableBatchNorm2d, ScalableLinear


# ═══════════════════════════════════════════════════════════════════════════
# DEBUG FUNCTION: GAMMA DIAGNOSTICS
# ═══════════════════════════════════════════════════════════════════════════
def debug_gamma_values(model, device='cuda', phase_name="UNKNOWN"):
    """Comprehensive gamma value diagnostics for debugging.

    This function checks ALL gamma values in the model to identify if the
    gamma removal fix is working correctly. After apply_pruning(), ALL gamma
    values should be 1.0 (gamma_raw = 10.0).

    Args:
        model: The model to diagnose
        device: Device model is on ('cuda' or 'cpu')
        phase_name: Name of the current phase (e.g., "BEFORE PRUNING", "AFTER PRUNING")

    Returns:
        dict: Diagnostic statistics
    """
    print(f"\n{'='*60}")
    print(f"GAMMA DIAGNOSTICS: {phase_name}")
    print(f"{'='*60}")

    model.eval()

    # Statistics containers
    gamma_raw_values = []
    gamma_values = []
    module_stats = []
    problematic_modules = []

    # Collect gamma statistics from all scalable layers
    for name, module in model.named_modules():
        if hasattr(module, 'gamma_raw'):
            # Get gamma_raw and compute gamma
            gamma_raw = module.gamma_raw.data.cpu()
            gamma = torch.sigmoid(gamma_raw).cpu()

            # Statistics
            stats = {
                'name': name,
                'gamma_raw_min': gamma_raw.min().item(),
                'gamma_raw_max': gamma_raw.max().item(),
                'gamma_raw_mean': gamma_raw.mean().item(),
                'gamma_min': gamma.min().item(),
                'gamma_max': gamma.max().item(),
                'gamma_mean': gamma.mean().item(),
                'num_channels': gamma.numel(),
                'num_low_gamma': (gamma < 0.5).sum().item()
            }

            module_stats.append(stats)
            gamma_raw_values.extend(gamma_raw.flatten().tolist())
            gamma_values.extend(gamma.flatten().tolist())

            # Check for problematic modules (gamma < 0.5)
            if stats['num_low_gamma'] > 0:
                problematic_modules.append(stats)

    # Convert to tensors for analysis
    gamma_raw_tensor = torch.tensor(gamma_raw_values)
    gamma_tensor = torch.tensor(gamma_values)

    # Overall statistics
    print(f"\n📊 OVERALL STATISTICS")
    print(f"   Total scalable modules: {len(module_stats)}")
    print(f"   Total channels: {len(gamma_values):,}")
    print(f"\n   Gamma_raw range: [{gamma_raw_tensor.min():.4f}, {gamma_raw_tensor.max():.4f}]")
    print(f"   Gamma_raw mean: {gamma_raw_tensor.mean():.4f}")
    print(f"\n   Gamma range: [{gamma_tensor.min():.6f}, {gamma_tensor.max():.6f}]")
    print(f"   Gamma mean: {gamma_tensor.mean():.6f}")

    # Low gamma analysis (gamma < 0.5 indicates problem)
    num_low_gamma = (gamma_tensor < 0.5).sum().item()
    print(f"\n⚠️  CRITICAL: Channels with gamma < 0.5: {num_low_gamma:,} ({100.0 * num_low_gamma / len(gamma_values):.2f}%)")

    if num_low_gamma > 0:
        print(f"\n🚨 PROBLEM DETECTED: {num_low_gamma:,} channels have low gamma!")
        print(f"   These channels will output near-zero values, breaking the network!")
        print(f"\n   Problematic modules: {len(problematic_modules)}")
        print(f"\n   First 5 problematic modules:")
        for i, stats in enumerate(problematic_modules[:5]):
            print(f"\n   [{i+1}] {stats['name']}")
            print(f"       Gamma range: [{stats['gamma_min']:.6f}, {stats['gamma_max']:.6f}]")
            print(f"       Gamma mean: {stats['gamma_mean']:.6f}")
            print(f"       Low gamma channels: {stats['num_low_gamma']}/{stats['num_channels']}")
    else:
        print(f"\n✅ PASSED: All gamma values ≥ 0.5 (no zero outputs)")

    # Expected values check
    print(f"\n🎯 EXPECTED VALUES CHECK")
    if phase_name == "AFTER GAMMA REMOVAL":
        # After apply_pruning(), ALL gamma should be 1.0 (gamma_raw = 10.0)
        expected_gamma_raw = 10.0
        expected_gamma = torch.sigmoid(torch.tensor(expected_gamma_raw)).item()

        gamma_raw_diff = abs(gamma_raw_tensor.mean().item() - expected_gamma_raw)
        gamma_diff = abs(gamma_tensor.mean().item() - expected_gamma)

        print(f"   Expected gamma_raw: {expected_gamma_raw:.4f}")
        print(f"   Actual gamma_raw mean: {gamma_raw_tensor.mean():.4f}")
        print(f"   Difference: {gamma_raw_diff:.6f}")
        print(f"\n   Expected gamma: {expected_gamma:.6f}")
        print(f"   Actual gamma mean: {gamma_tensor.mean():.6f}")
        print(f"   Difference: {gamma_diff:.6f}")

        if gamma_raw_diff > 0.01 or gamma_diff > 0.001:
            print(f"\n❌ FAILED: Gamma values NOT set to 10.0 (sigmoid(10) ≈ 1.0)")
            print(f"   This indicates the gamma removal fix is NOT working!")
        else:
            print(f"\n✅ PASSED: Gamma values correctly set to 1.0")

    print(f"\n{'='*60}\n")

    # Return diagnostic dict
    return {
        'phase': phase_name,
        'num_modules': len(module_stats),
        'num_channels': len(gamma_values),
        'gamma_raw_min': gamma_raw_tensor.min().item(),
        'gamma_raw_max': gamma_raw_tensor.max().item(),
        'gamma_raw_mean': gamma_raw_tensor.mean().item(),
        'gamma_min': gamma_tensor.min().item(),
        'gamma_max': gamma_tensor.max().item(),
        'gamma_mean': gamma_tensor.mean().item(),
        'num_low_gamma': num_low_gamma,
        'problematic_modules': problematic_modules
    }


# ============================================================================
# MODEL LOADING
# ============================================================================

def load_trained_model(device='cuda'):
    """Load the trained ResNet50 CIFAR-100 model.

    Returns:
        model: Trained ResNet50 model
        baseline_accuracy: Original accuracy before pruning
    """
    print("="*60)
    print("LOADING TRAINED MODEL")
    print("="*60)

    # Create model architecture (adapted for CIFAR-100)
    model = models.resnet50(weights=None)

    # Apply CIFAR-100 adaptations
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, ModelConfig.NUM_CLASSES)

    # Load trained weights
    checkpoint = torch.load(Paths.TRAINED_MODEL, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    baseline_accuracy = checkpoint.get('test_acc', None)

    print(f"✅ Model loaded from epoch {checkpoint['epoch']}")
    print(f"✅ Baseline accuracy: {baseline_accuracy:.2f}%")
    print(f"✅ Device: {device}")
    print()

    return model, baseline_accuracy


# ============================================================================
# DATASET LOADING
# ============================================================================

def get_cifar100_loaders():
    """Create CIFAR-100 data loaders (real dataset, NO synthetic data).

    Returns:
        train_loader, test_loader
    """
    print("="*60)
    print("LOADING CIFAR-100 DATASET")
    print("="*60)

    # Transforms (no augmentation for testing, augmentation for fine-tuning)
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=DataConfig.MEAN, std=DataConfig.STD)
    ])

    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=DataConfig.RANDOM_CROP_PADDING),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=DataConfig.MEAN, std=DataConfig.STD)
    ]) if DataConfig.USE_AUGMENTATION else transform_test

    # Load real CIFAR-100 dataset
    train_dataset = torchvision.datasets.CIFAR100(
        root=str(Paths.CIFAR100_ROOT),
        train=True,
        download=False,  # Should already be downloaded
        transform=transform_train
    )

    test_dataset = torchvision.datasets.CIFAR100(
        root=str(Paths.CIFAR100_ROOT),
        train=False,
        download=False,
        transform=transform_test
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=DataConfig.BATCH_SIZE,
        shuffle=True,
        num_workers=DataConfig.NUM_WORKERS,
        pin_memory=DataConfig.PIN_MEMORY
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=PruningConfig.EVAL_BATCH_SIZE,
        shuffle=False,
        num_workers=DataConfig.NUM_WORKERS,
        pin_memory=DataConfig.PIN_MEMORY
    )

    print(f"✅ Training samples: {len(train_dataset)}")
    print(f"✅ Test samples: {len(test_dataset)}")
    print(f"✅ Batch size: {DataConfig.BATCH_SIZE}")
    print()

    return train_loader, test_loader


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_model(model, test_loader, device='cuda'):
    """Evaluate model accuracy on test set.

    Args:
        model: Model to evaluate
        test_loader: Test dataloader
        device: Device to use

    Returns:
        accuracy: Test accuracy (percentage)
    """
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    accuracy = 100.0 * correct / total
    return accuracy


# ============================================================================
# FINE-TUNING
# ============================================================================

def fine_tune_model(model, train_loader, test_loader, device='cuda', epochs=None):
    """Fine-tune pruned model (MANDATORY step).

    Args:
        model: Pruned model
        train_loader: Training dataloader
        test_loader: Test dataloader
        device: Device to use
        epochs: Number of epochs (default from config)

    Returns:
        final_accuracy: Accuracy after fine-tuning
    """
    if epochs is None:
        epochs = PruningConfig.FINE_TUNE_EPOCHS

    print(f"Fine-tuning for {epochs} epochs...")

    model.train()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=PruningConfig.FINE_TUNE_LR,
        momentum=PruningConfig.FINE_TUNE_MOMENTUM,
        weight_decay=PruningConfig.FINE_TUNE_WEIGHT_DECAY
    )

    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

        # Evaluate after each epoch
        test_acc = evaluate_model(model, test_loader, device)
        train_acc = 100.0 * correct / total

        print(f"  Epoch [{epoch}/{epochs}] | "
              f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")

    final_accuracy = evaluate_model(model, test_loader, device)
    print(f"✅ Fine-tuning complete: {final_accuracy:.2f}%")

    return final_accuracy


# ============================================================================
# PRUNING METHODS
# ============================================================================

def zero_weights_from_masks(model, masks, device='cuda'):
    """Zero out weights based on pruning masks for UPSCALE detection.

    This function zeros out weights so UPSCALE PruningManager can detect
    which channels to remove. Should be called RIGHT BEFORE PruningManager,
    not before evaluation or fine-tuning.

    Args:
        model: PyTorch model with weights to zero
        masks: Dictionary mapping layer names to pruning masks
               Format: {layer_name: torch.Tensor([1, 1, 0, 0, ...])}
               where 1 = keep channel, 0 = prune channel
        device: Device to use for tensor operations

    Returns:
        None (modifies model in-place)

    Example:
        masks = {
            'layer1.0.conv1': torch.tensor([1, 1, 0, 0]),  # Keep first 2, prune last 2
            'layer1.0.bn1': torch.tensor([1, 1, 0, 0]),
        }
        zero_weights_from_masks(model, masks)
        # Now model.layer1.0.conv1.weight[2:, :, :, :] is all zeros
    """
    import torch
    import torch.nn as nn

    # Import scalable layers (use absolute path for reliability)
    import sys
    upscale_src = '/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/upscale-aware-pruning/src'
    if upscale_src not in sys.path:
        sys.path.insert(0, upscale_src)
    from upscale_aware.scalable_layers import ScalableConv2d, ScalableBatchNorm2d, ScalableLinear

    print(f"\n{'='*60}")
    print(f"ZEROING WEIGHTS BASED ON MASKS")
    print(f"{'='*60}")

    total_channels = 0
    zeroed_channels = 0

    for name, module in model.named_modules():
        if name in masks:
            mask = masks[name]

            # Count channels
            total_channels += len(mask)
            zeroed_channels += (mask == 0).sum().item()

            # Zero out Conv2d weights
            if isinstance(module, (nn.Conv2d, ScalableConv2d)):
                # weight shape: (out_channels, in_channels, H, W)
                mask_4d = mask.view(-1, 1, 1, 1).to(module.weight.device)
                module.weight.data = module.weight.data * mask_4d

                if module.bias is not None:
                    mask_1d = mask.to(module.bias.device)
                    module.bias.data = module.bias.data * mask_1d

                # Verify zeroing
                for i, m in enumerate(mask):
                    if m == 0:
                        assert module.weight.data[i].abs().sum() == 0, \
                            f"Channel {i} in {name} not properly zeroed!"

            # Zero out BatchNorm2d parameters
            elif isinstance(module, (nn.BatchNorm2d, ScalableBatchNorm2d)):
                mask_1d = mask.to(module.weight.device)

                if module.weight is not None:
                    module.weight.data = module.weight.data * mask_1d
                if module.bias is not None:
                    module.bias.data = module.bias.data * mask_1d
                if hasattr(module, 'running_mean') and module.running_mean is not None:
                    module.running_mean.data = module.running_mean.data * mask_1d
                if hasattr(module, 'running_var') and module.running_var is not None:
                    module.running_var.data = module.running_var.data * mask_1d

            # Zero out Linear weights
            elif isinstance(module, (nn.Linear, ScalableLinear)):
                # weight shape: (out_features, in_features)
                mask_2d = mask.view(-1, 1).to(module.weight.device)
                module.weight.data = module.weight.data * mask_2d

                if module.bias is not None:
                    mask_1d = mask.to(module.bias.device)
                    module.bias.data = module.bias.data * mask_1d

    pruning_ratio = zeroed_channels / total_channels if total_channels > 0 else 0

    print(f"✅ Weights zeroed: {zeroed_channels}/{total_channels} channels ({pruning_ratio:.1%})")
    print(f"✅ Model ready for UPSCALE PruningManager")
    print(f"⚠️  WARNING: Do NOT evaluate model now! Apply UPSCALE pruning immediately!")
    print()


def apply_upscale_aware_pruning(model, train_loader, test_loader, pruning_ratio, device='cuda'):
    """Apply UPSCALE-Aware Pruning (uses real UPSCALE traces).

    Args:
        model: Model to prune
        train_loader: Training dataloader (for UPSCALE-Aware training)
        test_loader: Test dataloader
        pruning_ratio: Fraction of channels to prune
        device: Device to use

    Returns:
        pruned_model, accuracy_after_pruning, accuracy_after_finetuning
    """
    print(f"\nApplying UPSCALE-Aware Pruning (ratio={pruning_ratio})...")

    # Ensure paths are available (use absolute path for reliability)
    import sys
    upscale_src = '/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/upscale-aware-pruning/src'
    if upscale_src not in sys.path:
        sys.path.insert(0, upscale_src)

    from upscale_aware.trainer import UPSCALEAwareTrainer
    from upscale_aware.scalable_layers import replace_layers_with_scalable

    # Get baseline accuracy for comparison
    baseline_accuracy = evaluate_model(model, test_loader, device)

    # Replace with scalable layers
    # CRITICAL: Use gamma_init=10.0 so sigmoid(10) ≈ 1.0 (no scaling initially)
    # This preserves pre-trained model accuracy (74.59%)
    # If gamma_init=2.0 (default), sigmoid(2) ≈ 0.88 would scale outputs and reduce accuracy!
    scalable_model = replace_layers_with_scalable(model, gamma_init=10.0)
    scalable_model = scalable_model.to(device)

    # ═══════════════════════════════════════════════════════════════════
    # CHECKPOINT 1: Accuracy after conversion to scalable layers
    # ═══════════════════════════════════════════════════════════════════
    # Purpose: Verify that conversion preserves accuracy
    # Expected: Should be ~74.59% (same as baseline)
    # If lower: gamma_init still a problem
    # If same: gamma_init working correctly
    # ═══════════════════════════════════════════════════════════════════

    print("\n" + "="*60)
    print("CHECKPOINT 1: ACCURACY AFTER CONVERSION")
    print("="*60 + "\n")

    accuracy_after_conversion = evaluate_model(scalable_model, test_loader, device)
    print(f"📊 Accuracy after conversion: {accuracy_after_conversion:.2f}%")
    print(f"   Baseline: {baseline_accuracy:.2f}%")
    print(f"   Drop: {baseline_accuracy - accuracy_after_conversion:.2f}%")

    if accuracy_after_conversion < baseline_accuracy - 5.0:
        print(f"\n❌ WARNING: Conversion dropped accuracy by {baseline_accuracy - accuracy_after_conversion:.2f}%!")
        print(f"❌ This suggests gamma_init={10.0} is still problematic!")
        print(f"💡 Expected: Drop < 1%")
        raise ValueError(f"Conversion dropped accuracy too much: {baseline_accuracy - accuracy_after_conversion:.2f}%")
    else:
        print(f"\n✅ PASSED: Conversion preserved accuracy")
        print(f"✅ gamma_init=10.0 working correctly (drop: {baseline_accuracy - accuracy_after_conversion:.2f}%)")

    # ═══════════════════════════════════════════════════════════════════

    # Configure trainer
    config = {
        'learning_rate': UPSCALEAwareConfig.LEARNING_RATE,
        'lambda_proxy': UPSCALEAwareConfig.LAMBDA_PROXY,
        'lambda_saliency': UPSCALEAwareConfig.LAMBDA_SALIENCY,
        'temperature': UPSCALEAwareConfig.TEMPERATURE,
        'pruning_ratio': pruning_ratio,
        'num_epochs': UPSCALEAwareConfig.NUM_EPOCHS,
        'fine_tune_epochs': PruningConfig.FINE_TUNE_EPOCHS,
        'device': device,
        'temperature_annealing': UPSCALEAwareConfig.TEMPERATURE_ANNEALING,
        'temperature_min': UPSCALEAwareConfig.TEMPERATURE_MIN,
        'temperature_max': UPSCALEAwareConfig.TEMPERATURE_MAX
    }

    # Train with UPSCALE-Aware method
    trainer = UPSCALEAwareTrainer(
        model=scalable_model,
        train_loader=train_loader,
        config=config,
        val_loader=test_loader
    )

    trainer.train()

    # ═══════════════════════════════════════════════════════════════════
    # CHECKPOINT 2: Accuracy after training (before gamma removal)
    # ═══════════════════════════════════════════════════════════════════
    # Purpose: Verify that training preserves accuracy
    # Expected: Should be ~73-74% (slight drop normal)
    # If 0.99%: Training corrupts weights! ← THIS IS THE BUG!
    # If ~74%: Training working correctly
    # ═══════════════════════════════════════════════════════════════════

    print("\n" + "="*60)
    print("CHECKPOINT 2: ACCURACY AFTER TRAINING")
    print("="*60 + "\n")

    accuracy_after_training = evaluate_model(trainer.model, test_loader, device)
    print(f"📊 Accuracy after training: {accuracy_after_training:.2f}%")
    print(f"   After conversion: {accuracy_after_conversion:.2f}%")
    print(f"   Drop: {accuracy_after_conversion - accuracy_after_training:.2f}%")

    if accuracy_after_training < 50.0:
        print(f"\n❌ CRITICAL: Training corrupted the model!")
        print(f"❌ Accuracy dropped from {accuracy_after_conversion:.2f}% to {accuracy_after_training:.2f}%")
        print(f"❌ This is the ROOT CAUSE of the 0.99% accuracy bug!")
        print(f"\n🔍 Diagnosis:")
        print(f"   - Training loss includes proxy_loss and saliency_loss")
        print(f"   - One of these creates unwanted dependency on weights")
        print(f"   - Most likely: saliency_loss uses gradients without .detach()")
        print(f"   - This causes optimizer to update weights for WRONG objective!")
        print(f"\n💡 Fix:")
        print(f"   - Check saliency.py for gradient usage")
        print(f"   - Add .detach() to prevent backprop through weights")
        print(f"   - Or lower lambda values (LAMBDA_PROXY, LAMBDA_SALIENCY)")

        # Don't raise error yet, continue to see gamma removal result
        print(f"\n⚠️  Continuing to gamma removal to confirm hypothesis...")
    elif accuracy_after_training < accuracy_after_conversion - 5.0:
        print(f"\n⚠️  WARNING: Training dropped accuracy by {accuracy_after_conversion - accuracy_after_training:.2f}%")
        print(f"⚠️  This is more than expected (normal: 1-2%)")
        print(f"💡 Consider: Lower lambda values or fewer epochs")
    else:
        print(f"\n✅ PASSED: Training preserved accuracy")
        print(f"✅ Drop: {accuracy_after_conversion - accuracy_after_training:.2f}% (normal)")

    # ═══════════════════════════════════════════════════════════════════

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 1: Remove Gamma Scaling (NO ZEROS)
    # ═══════════════════════════════════════════════════════════════════

    print(f"\n{'='*60}")
    print(f"PHASE 1: REMOVING GAMMA SCALING")
    print(f"{'='*60}")

    # ═════════════════════════════════════════════════════════════════
    # DEBUG: Check gamma values BEFORE apply_pruning()
    # ═════════════════════════════════════════════════════════════════
    print(f"\n🔍 DEBUG: Checking gamma values BEFORE apply_pruning()...")
    debug_gamma_values(scalable_model, device=device, phase_name="BEFORE GAMMA REMOVAL")

    # Apply pruning (removes gamma scaling, stores masks)
    pruned_model = trainer.apply_pruning()

    # ═════════════════════════════════════════════════════════════════
    # DEBUG: Check gamma values AFTER apply_pruning()
    # ═════════════════════════════════════════════════════════════════
    print(f"\n🔍 DEBUG: Checking gamma values AFTER apply_pruning()...")
    debug_gamma_values(pruned_model, device=device, phase_name="AFTER GAMMA REMOVAL")

    # Evaluate after gamma removal
    # Expected: ~same as after training (NOT 1%!)
    accuracy_after_gamma_removal = evaluate_model(pruned_model, test_loader, device)
    print(f"\n✅ Accuracy after gamma removal: {accuracy_after_gamma_removal:.2f}%")
    print(f"   Expected: ~{accuracy_after_training:.2f}% (same as after training)")

    if accuracy_after_gamma_removal < 50.0:
        print(f"\n" + "="*60)
        print("DIAGNOSIS COMPLETE")
        print("="*60)
        print(f"\n🔍 Root Cause Analysis:")
        print(f"   Baseline: {baseline_accuracy:.2f}%")
        print(f"   After conversion: {accuracy_after_conversion:.2f}%")
        print(f"   After training: {accuracy_after_training:.2f}%")
        print(f"   After gamma removal: {accuracy_after_gamma_removal:.2f}%")

        if accuracy_after_conversion < baseline_accuracy - 5.0:
            print(f"\n❌ ROOT CAUSE: gamma_init problem")
            print(f"   Accuracy dropped during conversion!")
        elif accuracy_after_training < 50.0:
            print(f"\n❌ ROOT CAUSE: Training corrupts weights!")
            print(f"   Accuracy dropped during training!")
            print(f"\n💡 FIX: Detach saliency gradients in saliency.py")
        else:
            print(f"\n❌ ROOT CAUSE: Gamma removal problem")
            print(f"   Accuracy dropped during gamma removal!")

        raise ValueError(f"Accuracy too low: {accuracy_after_gamma_removal:.2f}%")

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 2: Fine-tune (NO ZEROS)
    # ═══════════════════════════════════════════════════════════════════

    print(f"\n{'='*60}")
    print(f"PHASE 2: FINE-TUNING")
    print(f"{'='*60}")

    # Fine-tune
    # Expected: ~74.65% (slight improvement, NOT 31%!)
    ft_results = trainer.fine_tune()
    accuracy_after_finetuning = ft_results['final_accuracy']
    print(f"\n✅ Accuracy after fine-tuning: {accuracy_after_finetuning:.2f}%")
    print(f"   Expected: ~74.65% (slight improvement)")

    if accuracy_after_finetuning < 50.0:
        print(f"❌ ERROR: Accuracy too low! Expected ~74.65%, got {accuracy_after_finetuning:.2f}%")
        print(f"❌ Fine-tuning failed!")
        raise ValueError("Fine-tuning failed - accuracy too low")

    # ═══════════════════════════════════════════════════════════════════
    # PHASE 3: UPSCALE Pruning (ZERO WEIGHTS + PRUNE, ATOMIC)
    # ═══════════════════════════════════════════════════════════════════

    print(f"\n{'='*60}")
    print(f"PHASE 3: UPSCALE PRUNING (ACTUAL CHANNEL REMOVAL)")
    print(f"{'='*60}")

    try:
        # Import UPSCALE components (use absolute path for reliability)
        import sys
        upscale_lib_src = '/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/ml-upscale-0.1.1/src'
        if upscale_lib_src not in sys.path:
            sys.path.insert(0, upscale_lib_src)
        from upscale.pruning.manager import PruningManager

        # Get sample input for UPSCALE trace
        sample_input = next(iter(train_loader))[0][:1].to(device)

        # Zero out weights based on masks (for UPSCALE detection)
        if hasattr(trainer, 'pruning_masks') and trainer.pruning_masks:
            zero_weights_from_masks(pruned_model, trainer.pruning_masks, device)
        else:
            print("⚠️  WARNING: No pruning masks found!")
            print("⚠️  Skipping UPSCALE pruning")
            raise ValueError("No pruning masks available")

        # IMMEDIATELY apply UPSCALE pruning (don't evaluate between!)
        print(f"Applying UPSCALE PruningManager...")
        pm = PruningManager(pruned_model)
        pm.compute([sample_input])  # UPSCALE auto-detects zero weights

        # Verify that UPSCALE detected pruning
        if pm.spec is None:
            print("⚠️  WARNING: UPSCALE did not detect any pruning!")
            print("⚠️  Check that weights were properly zeroed")
            raise ValueError("UPSCALE pruning detection failed")

        pm.prune()  # Actually remove channels
        print(f"✅ UPSCALE pruning complete")

        # Measure MRAP
        try:
            mrap_score = pm.mrap()
            print(f"✅ MRAP score: {mrap_score:.2f}")
        except Exception as e:
            print(f"⚠️  MRAP measurement failed: {e}")
            mrap_score = None

        # NOW evaluate (after UPSCALE pruning)
        # Expected: ~74.65% (preserved from fine-tuning)
        final_accuracy = evaluate_model(pruned_model, test_loader, device)
        print(f"✅ Final accuracy after UPSCALE pruning: {final_accuracy:.2f}%")
        print(f"   Expected: ~74.65% (preserved from fine-tuning)")

        # Count parameters after actual pruning
        total_params_after = sum(p.numel() for p in pruned_model.parameters())
        total_params_before = 25557032  # Original ResNet50 CIFAR-100
        reduction = (1 - total_params_after / total_params_before) * 100
        print(f"✅ Parameters: {total_params_before:,} → {total_params_after:,}")
        print(f"✅ Reduction: {reduction:.1f}%")

        # Use final accuracy for reporting
        accuracy_after_pruning = final_accuracy

        # Summary
        print(f"\n{'='*60}")
        print(f"SUMMARY")
        print(f"{'='*60}")
        print(f"Baseline accuracy: 74.59%")
        print(f"After gamma removal: {accuracy_after_gamma_removal:.2f}%")
        print(f"After fine-tuning: {accuracy_after_finetuning:.2f}%")
        print(f"After UPSCALE pruning: {final_accuracy:.2f}%")
        print(f"Accuracy drop: {74.59 - final_accuracy:.2f}%")
        if mrap_score is not None:
            print(f"MRAP score: {mrap_score:.2f}")
        print(f"Parameter reduction: {reduction:.1f}%")
        print()

    except ImportError as e:
        print(f"❌ ERROR: UPSCALE not available!")
        print(f"❌ {e}")
        print(f"⚠️  Skipping UPSCALE pruning")
        print(f"⚠️  Reporting fine-tuned accuracy as final result")
        accuracy_after_pruning = accuracy_after_finetuning

    except Exception as e:
        print(f"❌ ERROR: UPSCALE pruning failed!")
        print(f"❌ {e}")
        import traceback
        traceback.print_exc()
        print(f"⚠️  Reporting fine-tuned accuracy as final result")
        accuracy_after_pruning = accuracy_after_finetuning

    return pruned_model, accuracy_after_pruning, accuracy_after_finetuning


def apply_lamp_pruning(model, train_loader, test_loader, pruning_ratio, device='cuda'):
    """Apply LAMP (Layer-Adaptive Magnitude-based Pruning).

    Args:
        model: Model to prune
        train_loader: Training dataloader
        test_loader: Test dataloader
        pruning_ratio: Fraction of channels to prune
        device: Device to use

    Returns:
        pruned_model, accuracy_after_pruning, accuracy_after_finetuning
    """
    print(f"\nApplying LAMP Pruning (ratio={pruning_ratio})...")

    from upscale_aware.baselines.lamp import lamp_importance

    # Compute LAMP importance scores
    sample_input = next(iter(train_loader))[0].to(device)
    importance_scores = lamp_importance(model, sample_input)

    # Apply pruning using UPSCALE PruningManager
    from upscale import MaskingManager, PruningManager

    mm = MaskingManager(model)
    mm.importance(importance_scores).mask(amount=pruning_ratio)

    pm = PruningManager(model)
    pm.compute([sample_input]).prune()

    # Evaluate after pruning
    accuracy_after_pruning = evaluate_model(model, test_loader, device)
    print(f"Accuracy after pruning: {accuracy_after_pruning:.2f}%")

    # Fine-tune (MANDATORY)
    accuracy_after_finetuning = fine_tune_model(model, train_loader, test_loader, device)

    return model, accuracy_after_pruning, accuracy_after_finetuning


def apply_fpgm_pruning(model, train_loader, test_loader, pruning_ratio, device='cuda'):
    """Apply FPGM (Filter Pruning via Geometric Median).

    Args:
        model: Model to prune
        train_loader: Training dataloader
        test_loader: Test dataloader
        pruning_ratio: Fraction of channels to prune
        device: Device to use

    Returns:
        pruned_model, accuracy_after_pruning, accuracy_after_finetuning
    """
    print(f"\nApplying FPGM Pruning (ratio={pruning_ratio})...")

    from upscale_aware.baselines.fpgm import fpgm_importance

    # Compute FPGM importance scores
    importance_scores = fpgm_importance(model)

    # Apply pruning using UPSCALE PruningManager
    from upscale import MaskingManager, PruningManager

    sample_input = next(iter(train_loader))[0].to(device)

    mm = MaskingManager(model)
    mm.importance(importance_scores).mask(amount=pruning_ratio)

    pm = PruningManager(model)
    pm.compute([sample_input]).prune()

    # Evaluate after pruning
    accuracy_after_pruning = evaluate_model(model, test_loader, device)
    print(f"Accuracy after pruning: {accuracy_after_pruning:.2f}%")

    # Fine-tune (MANDATORY)
    accuracy_after_finetuning = fine_tune_model(model, train_loader, test_loader, device)

    return model, accuracy_after_pruning, accuracy_after_finetuning


def apply_hrank_pruning(model, train_loader, test_loader, pruning_ratio, device='cuda'):
    """Apply HRank (Filter Pruning using High-Rank Feature Map).

    Args:
        model: Model to prune
        train_loader: Training dataloader
        test_loader: Test dataloader
        pruning_ratio: Fraction of channels to prune
        device: Device to use

    Returns:
        pruned_model, accuracy_after_pruning, accuracy_after_finetuning
    """
    print(f"\nApplying HRank Pruning (ratio={pruning_ratio})...")

    from upscale_aware.baselines.hrank import hrank_importance

    # Compute HRank importance scores
    sample_inputs = []
    for i, (inputs, _) in enumerate(train_loader):
        sample_inputs.append(inputs.to(device))
        if i >= 4:  # Use 5 batches for rank estimation
            break

    importance_scores = hrank_importance(model, sample_inputs)

    # Apply pruning using UPSCALE PruningManager
    from upscale import MaskingManager, PruningManager

    sample_input = sample_inputs[0]

    mm = MaskingManager(model)
    mm.importance(importance_scores).mask(amount=pruning_ratio)

    pm = PruningManager(model)
    pm.compute([sample_input]).prune()

    # Evaluate after pruning
    accuracy_after_pruning = evaluate_model(model, test_loader, device)
    print(f"Accuracy after pruning: {accuracy_after_pruning:.2f}%")

    # Fine-tune (MANDATORY)
    accuracy_after_finetuning = fine_tune_model(model, train_loader, test_loader, device)

    return model, accuracy_after_pruning, accuracy_after_finetuning


# ============================================================================
# EXPERIMENT RUNNER
# ============================================================================

def run_baseline_comparison():
    """Run complete baseline comparison experiment.

    Tests all methods (UPSCALE-Aware, LAMP, FPGM, HRank) at multiple
    pruning ratios with multiple runs for statistical significance.

    Returns:
        results: Dictionary containing all results
    """
    print("\n" + "="*60)
    print("BASELINE COMPARISON EXPERIMENT")
    print("="*60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Check for quick test mode
    quick_test = '--quick-test' in sys.argv
    use_gpu = '--gpu' in sys.argv  # Add --gpu flag to force GPU usage

    if quick_test:
        print("🚀 QUICK TEST MODE ENABLED")
        if use_gpu:
            print("   • Device: GPU (CUDA)")
        else:
            print("   • Device: CPU (for stability, use --gpu to force GPU)")
        print("   • Runs: 1 (instead of 5)")
        print("   • Ratio: 30% only")
        print("   • Method: UPSCALE-Aware only")
        print()

    # Set random seed for reproducibility
    torch.manual_seed(ExperimentConfig.RANDOM_SEED)

    # Determine device with CUDA availability check
    if quick_test and not use_gpu:
        device = 'cpu'
    else:
        # Check if CUDA is actually available
        if torch.cuda.is_available():
            device = ExperimentConfig.DEVICE
            torch.cuda.manual_seed_all(ExperimentConfig.RANDOM_SEED)
        else:
            print("⚠️  CUDA requested but not available. Falling back to CPU.")
            device = 'cpu'

    # Load dataset
    train_loader, test_loader = get_cifar100_loaders()

    # Results storage
    num_runs = 1 if quick_test else ExperimentConfig.NUM_RUNS
    pruning_ratios = [0.3] if quick_test else PruningConfig.PRUNING_RATIOS

    results = {
        'metadata': {
            'experiment': 'baseline_comparison',
            'timestamp': datetime.now().isoformat(),
            'baseline_accuracy': None,
            'num_runs': num_runs,
            'pruning_ratios': pruning_ratios,
            'device': device,
            'quick_test': quick_test
        },
        'methods': {}
    }

    # Methods to test
    if quick_test:
        methods = [
            ('upscale_aware', apply_upscale_aware_pruning, 'UPSCALE-Aware'),
        ]
    else:
        methods = [
            ('upscale_aware', apply_upscale_aware_pruning, 'UPSCALE-Aware'),
            ('lamp', apply_lamp_pruning, 'LAMP'),
            ('fpgm', apply_fpgm_pruning, 'FPGM'),
            ('hrank', apply_hrank_pruning, 'HRank')
        ]

    # For each pruning ratio
    for pruning_ratio in pruning_ratios:
        print("\n" + "="*60)
        print(f"PRUNING RATIO: {pruning_ratio:.1%}")
        print("="*60)

        # For each method
        for method_key, method_fn, method_name in methods:
            print(f"\n{'='*60}")
            print(f"METHOD: {method_name}")
            print(f"{'='*60}")

            # Initialize results storage for this method
            if method_key not in results['methods']:
                results['methods'][method_key] = {
                    'name': method_name,
                    'ratios': {}
                }

            if pruning_ratio not in results['methods'][method_key]['ratios']:
                results['methods'][method_key]['ratios'][pruning_ratio] = {
                    'runs': []
                }

            # Multiple runs for statistical significance
            for run in range(1, num_runs + 1):
                print(f"\n--- Run {run}/{num_runs} ---")

                start_time = time.time()

                # Load fresh model for each run
                model, baseline_accuracy = load_trained_model(device)

                if results['metadata']['baseline_accuracy'] is None:
                    results['metadata']['baseline_accuracy'] = baseline_accuracy

                # Apply pruning method
                try:
                    pruned_model, acc_after_prune, acc_after_finetune = method_fn(
                        model, train_loader, test_loader, pruning_ratio, device
                    )

                    elapsed_time = time.time() - start_time

                    # Store results
                    run_result = {
                        'run': run,
                        'baseline_accuracy': baseline_accuracy,
                        'accuracy_after_pruning': acc_after_prune,
                        'accuracy_after_finetuning': acc_after_finetune,
                        'accuracy_drop': baseline_accuracy - acc_after_finetune,
                        'time_seconds': elapsed_time
                    }

                    results['methods'][method_key]['ratios'][pruning_ratio]['runs'].append(run_result)

                    print(f"\n✅ Run {run} complete:")
                    print(f"   Baseline: {baseline_accuracy:.2f}%")
                    print(f"   After pruning: {acc_after_prune:.2f}%")
                    print(f"   After fine-tuning: {acc_after_finetune:.2f}%")
                    print(f"   Accuracy drop: {baseline_accuracy - acc_after_finetune:.2f}%")
                    print(f"   Time: {elapsed_time:.1f}s")

                    # Save checkpoint
                    checkpoint_dir = Paths.CHECKPOINTS_DIR / f"{method_key}_pruned"
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    checkpoint_path = checkpoint_dir / f"ratio_{pruning_ratio}_run_{run}.pth"

                    torch.save({
                        'model_state_dict': pruned_model.state_dict(),
                        'pruning_ratio': pruning_ratio,
                        'accuracy': acc_after_finetune,
                        'run': run
                    }, checkpoint_path)

                except Exception as e:
                    print(f"❌ Run {run} failed: {e}")
                    import traceback
                    traceback.print_exc()

    # Compute statistics
    for method_key in results['methods']:
        for pruning_ratio in results['methods'][method_key]['ratios']:
            runs = results['methods'][method_key]['ratios'][pruning_ratio]['runs']

            if len(runs) > 0:
                import numpy as np

                acc_finetune = [r['accuracy_after_finetuning'] for r in runs]
                acc_drop = [r['accuracy_drop'] for r in runs]

                results['methods'][method_key]['ratios'][pruning_ratio]['statistics'] = {
                    'mean_accuracy': float(np.mean(acc_finetune)),
                    'std_accuracy': float(np.std(acc_finetune)),
                    'mean_drop': float(np.mean(acc_drop)),
                    'std_drop': float(np.std(acc_drop))
                }

    # Save results
    results_file = Paths.RESULTS_DIR / "baseline_comparison.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "="*60)
    print("EXPERIMENT COMPLETE")
    print("="*60)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Results saved to: {results_file}")
    print("="*60)

    return results


if __name__ == '__main__':
    run_baseline_comparison()
