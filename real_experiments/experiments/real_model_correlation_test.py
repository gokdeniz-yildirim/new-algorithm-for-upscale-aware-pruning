"""
Real Pre-trained Model Correlation Test

Tests the correlation between proxy loss and actual UPSCALE MRAP
using the REAL pre-trained ResNet50 CIFAR-100 model.

This validates that normalization fix maintains correlation.
"""

import sys
import os
from pathlib import Path

# Add paths for imports (same as baseline_comparison.py)
upscale_aware_src = str(Path(__file__).parent.parent.parent / "upscale-aware-pruning" / "src")
config_path = str(Path(__file__).parent.parent)

if upscale_aware_src not in sys.path:
    sys.path.insert(0, upscale_aware_src)
if config_path not in sys.path:
    sys.path.insert(0, config_path)

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import datasets, transforms
import numpy as np
from scipy.stats import pearsonr, spearmanr

from config import Paths, ModelConfig
from upscale_aware.scalable_layers import replace_layers_with_scalable
from upscale_aware.validation import analyze_proxy_upscale_correlation


def load_real_trained_model(device='cpu'):
    """Load the real pre-trained ResNet50 CIFAR-100 model.

    Returns:
        model: Trained ResNet50 model
        accuracy: Test accuracy
    """
    print("Loading real pre-trained ResNet50 CIFAR-100 model...")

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
    model.eval()

    accuracy = checkpoint.get('test_acc', None)

    print(f"✅ Model loaded from epoch {checkpoint['epoch']}")
    print(f"✅ Baseline accuracy: {accuracy:.2f}%")

    return model, accuracy


def get_cifar100_sample(device='cpu'):
    """Get a sample input from CIFAR-100 dataset.

    Returns:
        sample_input: Tensor of shape (1, 3, 32, 32)
    """
    print("Loading CIFAR-100 sample...")

    # CIFAR-100 normalization (same as training)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.5071, 0.4867, 0.4408],
            std=[0.2675, 0.2565, 0.2761]
        )
    ])

    dataset = datasets.CIFAR100(
        root=str(Paths.DATA_DIR),
        train=False,
        download=False,
        transform=transform
    )

    # Get first sample
    sample_input, _ = dataset[0]
    sample_input = sample_input.unsqueeze(0).to(device)

    print(f"✅ Sample shape: {sample_input.shape}")

    return sample_input


def test_correlation_with_normalization(
    model,
    sample_input,
    n_samples=50,
    temperature=1.0
):
    """Test correlation between proxy loss and UPSCALE MRAP.

    Args:
        model: Pre-trained model
        sample_input: Input tensor
        n_samples: Number of random gamma samples to test
        temperature: Temperature for proxy loss

    Returns:
        results: Dictionary with correlation results
    """
    print(f"\nTesting correlation with {n_samples} samples, T={temperature}...")

    # Run correlation analysis
    results = analyze_proxy_upscale_correlation(
        model=model,
        sample_input=sample_input,
        n_samples=n_samples,
        temperature=temperature,
        verbose=True
    )

    return results


def main():
    """Run correlation test with real pre-trained model."""
    print("=" * 70)
    print("🔬 REAL MODEL CORRELATION TEST")
    print("=" * 70)
    print("\nObjective: Validate proxy-MRAP correlation with REAL pre-trained model")
    print("Expected: Pearson correlation ≥ 0.7 (after normalization fix)")
    print("=" * 70)

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n📍 Device: {device}")

    # Load real model
    print("\n" + "=" * 70)
    print("STEP 1: LOAD REAL PRE-TRAINED MODEL")
    print("=" * 70)
    model, baseline_accuracy = load_real_trained_model(device)

    # Convert to scalable
    print("\n" + "=" * 70)
    print("STEP 2: CONVERT TO SCALABLE LAYERS")
    print("=" * 70)
    print("⚠️  CRITICAL: Using gamma_init=10.0 (sigmoid ≈ 1.0)")
    print("   This preserves pre-trained accuracy!")
    scalable_model = replace_layers_with_scalable(model, gamma_init=10.0)
    scalable_model = scalable_model.to(device)
    scalable_model.eval()
    print("✅ Model converted to scalable layers")

    # Get sample input
    print("\n" + "=" * 70)
    print("STEP 3: LOAD CIFAR-100 SAMPLE")
    print("=" * 70)
    sample_input = get_cifar100_sample(device)

    # Test multiple temperatures
    print("\n" + "=" * 70)
    print("STEP 4: CORRELATION TESTING")
    print("=" * 70)

    temperatures = [0.5, 1.0, 2.0]
    results_by_temp = {}

    for temp in temperatures:
        print(f"\n{'─' * 70}")
        print(f"Testing Temperature T={temp}")
        print(f"{'─' * 70}")

        results = test_correlation_with_normalization(
            scalable_model,
            sample_input,
            n_samples=50,
            temperature=temp
        )

        results_by_temp[temp] = results

        # Print results
        if results['n_valid'] > 2:
            pearson_corr = results['pearson_corr']
            spearman_corr = results['spearman_corr']

            status = "✅ PASS" if pearson_corr >= 0.7 else "❌ FAIL"

            print(f"\n📊 Results for T={temp}:")
            print(f"   • Pearson correlation:  {pearson_corr:.4f} {status}")
            print(f"   • Spearman correlation: {spearman_corr:.4f}")
            print(f"   • Valid samples: {results['n_valid']}/{results['n_total']}")
        else:
            print(f"\n❌ Not enough valid samples: {results['n_valid']}/{results['n_total']}")

    # Summary
    print("\n" + "=" * 70)
    print("📊 SUMMARY")
    print("=" * 70)

    print(f"\n✓ Model: ResNet50 CIFAR-100")
    print(f"✓ Baseline Accuracy: {baseline_accuracy:.2f}%")
    print(f"✓ Gamma Init: 10.0 (sigmoid ≈ 1.0)")
    print(f"✓ Normalization: Applied (proxy_loss / num_nodes)")

    print("\n📊 Correlation Results:")
    print("   Temp  | Pearson  | Spearman | Status")
    print("   " + "-" * 45)

    all_pass = True
    for temp in sorted(results_by_temp.keys()):
        result = results_by_temp[temp]
        if result['n_valid'] > 2:
            pearson = result['pearson_corr']
            spearman = result['spearman_corr']
            status = "✅ PASS" if pearson >= 0.7 else "❌ FAIL"

            if pearson < 0.7:
                all_pass = False

            print(f"   {temp:4.1f}  | {pearson:7.4f} | {spearman:8.4f} | {status}")
        else:
            print(f"   {temp:4.1f}  | N/A      | N/A      | ❌ SKIP")
            all_pass = False

    print("\n" + "=" * 70)
    if all_pass:
        print("✅ SUCCESS: Proxy loss correlates well with UPSCALE MRAP!")
        print("   All temperatures show correlation ≥ 0.7")
        print("   Normalization fix VALIDATED with real model!")
    else:
        print("❌ FAILURE: Correlation below threshold!")
        print("   Some temperatures show correlation < 0.7")
        print("   Further investigation needed!")
    print("=" * 70)


if __name__ == "__main__":
    main()
