#!/usr/bin/env python3
"""
Validation Test for Gamma Removal Fix (Using Pre-Trained Model).

Tests that the gamma removal fix works correctly with a TRAINED model:
1. Load pre-trained ResNet50 model (~74% accuracy)
2. Convert to scalable layers
3. Apply gamma removal (set ALL gamma to 1.0)
4. Verify accuracy preserved (~74%, NOT 1%!)

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-30
"""

import sys
from pathlib import Path

# Add paths
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from upscale_aware.scalable_layers import replace_layers_with_scalable


def get_cifar100_test_loader(batch_size=100):
    """Get CIFAR-100 test loader."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    ])

    dataset = torchvision.datasets.CIFAR100(
        root='/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/model_training/data',
        train=False,
        download=False,
        transform=transform
    )

    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)


def evaluate_model(model, test_loader, device='cpu'):
    """Evaluate model accuracy."""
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


def apply_gamma_removal(model):
    """Remove gamma scaling from all scalable layers.

    Sets ALL gamma_raw to 10.0 (sigmoid(10) ≈ 1.0), removing scaling completely.
    This is the CORRECT approach - not sigmoid(-10) which creates zero outputs!
    """
    print(f"\n{'='*60}")
    print(f"REMOVING GAMMA SCALING")
    print(f"{'='*60}")

    gamma_count = 0

    for name, module in model.named_modules():
        if hasattr(module, 'gamma_raw'):
            # Set ALL gamma_raw to 10.0 (sigmoid(10) ≈ 1.0)
            module.gamma_raw.data.fill_(10.0)
            module.gamma_raw.requires_grad = False
            gamma_count += module.gamma_raw.numel()

    print(f"✅ Gamma scaling removed from {gamma_count:,} channels")
    print(f"✅ All channels active (no pruning)")
    print()

    return model


def main():
    """Run validation test with pre-trained model."""
    print("="*60)
    print("GAMMA REMOVAL FIX VALIDATION (PRE-TRAINED MODEL)")
    print("="*60)
    print()

    # Force CPU for stability
    device = 'cpu'
    print(f"Device: {device} (CPU for stability)")

    # Load test dataset
    print("\nLoading CIFAR-100 test dataset...")
    test_loader = get_cifar100_test_loader()
    print(f"✅ Test: {len(test_loader.dataset)} samples")

    # Load pre-trained model
    print("\nLoading pre-trained ResNet50 model...")
    checkpoint_path = '/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/model_training/checkpoints/best_model.pth'

    # Create model architecture (ResNet50 for CIFAR-100)
    model = torchvision.models.resnet50(weights=None)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, 100)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    print(f"✅ Model loaded from {checkpoint_path}")

    # Evaluate baseline (trained model)
    print("\nEvaluating baseline (trained model)...")
    baseline_acc = evaluate_model(model, test_loader, device)
    print(f"Baseline accuracy (trained): {baseline_acc:.2f}%")
    print(f"   Note: Should be around 74% (fully trained)")

    if baseline_acc < 50.0:
        print("❌ ERROR: Baseline accuracy too low!")
        print("❌ Check that the pre-trained model loaded correctly")
        return False

    # Convert to scalable layers
    print("\nConverting to scalable layers...")
    scalable_model = replace_layers_with_scalable(model, gamma_init=2.0)
    scalable_model = scalable_model.to(device)
    print("✅ Converted to scalable layers")

    # Evaluate after conversion (should be same as baseline)
    print("\nEvaluating after conversion to scalable layers...")
    after_conversion_acc = evaluate_model(scalable_model, test_loader, device)
    print(f"After conversion: {after_conversion_acc:.2f}%")

    acc_diff = abs(after_conversion_acc - baseline_acc)
    if acc_diff > 1.0:
        print(f"❌ FAILED: Accuracy changed by {acc_diff:.2f}% after conversion")
        print("❌ Scalable layers may have issues")
        return False
    else:
        print(f"✅ PASSED: Accuracy preserved (diff: {acc_diff:.2f}%)")

    # TEST: Apply gamma removal
    print("\n" + "="*60)
    print("TEST: Gamma Removal (Should Preserve Accuracy)")
    print("="*60)

    scalable_model = apply_gamma_removal(scalable_model)

    # Evaluate after gamma removal
    after_gamma_removal_acc = evaluate_model(scalable_model, test_loader, device)
    print(f"\nAfter gamma removal: {after_gamma_removal_acc:.2f}%")

    # Check accuracy preserved
    acc_diff = abs(after_gamma_removal_acc - baseline_acc)

    if acc_diff < 2.0:
        print(f"✅ PASSED: Accuracy preserved (diff: {acc_diff:.2f}%)")
    else:
        print(f"❌ FAILED: Accuracy changed by {acc_diff:.2f}%")
        return False

    if after_gamma_removal_acc < 50.0:
        print(f"❌ FAILED: Accuracy catastrophically low ({after_gamma_removal_acc:.2f}%)")
        print("   This indicates the sigmoid(-10) bug is NOT fixed!")
        return False

    # Summary
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    print(f"Baseline (trained):         {baseline_acc:.2f}%")
    print(f"After conversion:           {after_conversion_acc:.2f}%")
    print(f"After gamma removal:        {after_gamma_removal_acc:.2f}% ✅ PRESERVED!")
    print()
    print("✅ Gamma removal preserves accuracy - PASSED")
    print()
    print("🎉 GAMMA REMOVAL FIX VALIDATED!")
    print()
    print("Key Improvements:")
    print("  • No more sigmoid(-10) zeroing channels")
    print("  • All gamma values set to 1.0")
    print("  • Accuracy preserved after gamma removal")
    print("  • Ready for Phase 2 (fine-tuning) and Phase 3 (UPSCALE pruning)")
    print()
    print("Expected Full Workflow Results:")
    print("  • After gamma removal: ~74.59% (same as baseline) ✅")
    print("  • After fine-tuning: ~74.65%")
    print("  • After UPSCALE pruning: ~74.65% (30% params reduced)")
    print("="*60)

    return True


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
