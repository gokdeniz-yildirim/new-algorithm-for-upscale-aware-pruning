"""
Visualization script for proxy-UPSCALE MRAP correlation analysis.

This script generates scatter plots and analysis visualizations to assess
the correlation between our differentiable proxy MRAP and UPSCALE's actual MRAP.

CRITICAL: Visual confirmation that correlation ≥ 0.7 is required.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, spearmanr
import torchvision
from torchvision import transforms
import warnings
warnings.filterwarnings('ignore')

from upscale_aware.validation import (
    analyze_proxy_upscale_correlation,
    validate_proxy_loss_approximation
)
from upscale_aware.utils import extract_consumer_connections
from upscale_aware.proxy_loss import ProxyLossModule


def create_correlation_scatter_plot(
    proxy_mraps: np.ndarray,
    actual_mraps: np.ndarray,
    temperature: float,
    model_name: str,
    save_path: Path = None
):
    """Create scatter plot of proxy vs actual MRAP values.

    Args:
        proxy_mraps: Array of proxy MRAP values
        actual_mraps: Array of actual UPSCALE MRAP values
        temperature: Temperature used for proxy loss
        model_name: Name of the model tested
        save_path: Optional path to save figure
    """
    # Calculate correlations
    pearson_corr, pearson_p = pearsonr(proxy_mraps, actual_mraps)
    spearman_corr, spearman_p = spearmanr(proxy_mraps, actual_mraps)

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))

    # Scatter plot
    ax.scatter(actual_mraps, proxy_mraps, alpha=0.6, s=50)

    # Perfect correlation line
    min_val = min(actual_mraps.min(), proxy_mraps.min())
    max_val = max(actual_mraps.max(), proxy_mraps.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5, label='Perfect Correlation')

    # Fit line
    z = np.polyfit(actual_mraps, proxy_mraps, 1)
    p = np.poly1d(z)
    ax.plot(actual_mraps, p(actual_mraps), 'b-', alpha=0.7, label='Fitted Line')

    # Labels and title
    ax.set_xlabel('Actual UPSCALE MRAP', fontsize=12)
    ax.set_ylabel('Proxy MRAP (Our Method)', fontsize=12)
    ax.set_title(f'{model_name} - Temperature={temperature}\n'
                f'Pearson ρ={pearson_corr:.3f} (p={pearson_p:.4f}), '
                f'Spearman ρ={spearman_corr:.3f}', fontsize=14)

    # Add correlation threshold line annotation
    ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)
    ax.axvline(x=0, color='gray', linestyle='-', alpha=0.3)

    # Add legend
    ax.legend(loc='upper left')

    # Add grid
    ax.grid(True, alpha=0.3)

    # Add success/failure indicator
    if pearson_corr >= 0.7:
        ax.text(0.05, 0.95, '✅ CORRELATION SUFFICIENT',
               transform=ax.transAxes, fontsize=12, color='green',
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    else:
        ax.text(0.05, 0.95, '❌ CORRELATION INSUFFICIENT',
               transform=ax.transAxes, fontsize=12, color='red',
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.show()

    return fig


def create_temperature_comparison_plot(
    results_by_temperature: dict,
    model_name: str,
    save_path: Path = None
):
    """Create comparison plot across different temperatures.

    Args:
        results_by_temperature: Dict mapping temperature to correlation results
        model_name: Name of the model tested
        save_path: Optional path to save figure
    """
    temperatures = sorted(results_by_temperature.keys())
    pearson_corrs = [results_by_temperature[t]['pearson_corr'] for t in temperatures]
    spearman_corrs = [results_by_temperature[t]['spearman_corr'] for t in temperatures]

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))

    # Plot correlations
    ax.plot(temperatures, pearson_corrs, 'o-', label='Pearson', linewidth=2, markersize=8)
    ax.plot(temperatures, spearman_corrs, 's-', label='Spearman', linewidth=2, markersize=8)

    # Add threshold line
    ax.axhline(y=0.7, color='red', linestyle='--', alpha=0.7, label='Required Threshold (0.7)')

    # Formatting
    ax.set_xlabel('Temperature', fontsize=12)
    ax.set_ylabel('Correlation Coefficient', fontsize=12)
    ax.set_title(f'{model_name} - Correlation vs Temperature', fontsize=14)
    ax.set_xscale('log')
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Annotate best temperature
    best_temp = temperatures[np.argmax(pearson_corrs)]
    best_corr = max(pearson_corrs)
    ax.annotate(f'Best: T={best_temp}, ρ={best_corr:.3f}',
               xy=(best_temp, best_corr), xytext=(best_temp*2, best_corr-0.1),
               arrowprops=dict(arrowstyle='->', color='green'))

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.show()

    return fig


def create_sparsity_comparison_plot(
    proxy_mraps_by_ratio: dict,
    actual_mraps_by_ratio: dict,
    model_name: str,
    save_path: Path = None
):
    """Create comparison plot across different pruning ratios.

    Args:
        proxy_mraps_by_ratio: Dict mapping ratio to proxy MRAP values
        actual_mraps_by_ratio: Dict mapping ratio to actual MRAP values
        model_name: Name of the model tested
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ratios = sorted(proxy_mraps_by_ratio.keys())

    for idx, ratio in enumerate(ratios):
        ax = axes[idx]

        proxy = proxy_mraps_by_ratio[ratio]
        actual = actual_mraps_by_ratio[ratio]

        # Calculate correlation
        if len(proxy) > 2 and len(actual) > 2:
            corr, _ = pearsonr(proxy, actual)
        else:
            corr = 0.0

        # Scatter plot
        ax.scatter(actual, proxy, alpha=0.6)

        # Perfect correlation line
        min_val = min(actual.min(), proxy.min())
        max_val = max(actual.max(), proxy.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.5)

        # Labels
        ax.set_xlabel('Actual MRAP')
        ax.set_ylabel('Proxy MRAP')
        ax.set_title(f'Pruning Ratio {ratio:.1f}\nρ = {corr:.3f}')
        ax.grid(True, alpha=0.3)

    fig.suptitle(f'{model_name} - Correlation at Different Sparsity Levels', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved plot to {save_path}")

    plt.show()

    return fig


def main():
    """Run visualization analysis."""
    print("=" * 60)
    print("🎨 PROXY-UPSCALE CORRELATION VISUALIZATION")
    print("=" * 60)

    # Setup output directory
    output_dir = Path("experiments/outputs/visualizations")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load models
    print("\n📦 Loading models...")
    resnet18 = torchvision.models.resnet18(pretrained=True)
    resnet18.eval()

    mobilenet = torchvision.models.mobilenet_v2(pretrained=True)
    mobilenet.eval()

    # Load sample data
    print("📊 Loading CIFAR-100 sample...")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = torchvision.datasets.CIFAR100(
        root='./data',
        train=False,
        download=True,
        transform=transform
    )

    sample_input = dataset[0][0].unsqueeze(0)

    # Test different temperatures
    temperatures = [0.1, 0.5, 1.0, 5.0, 10.0]

    print("\n🔬 Analyzing ResNet18...")
    resnet_results = {}

    for temp in temperatures:
        print(f"   Testing temperature T={temp}...")
        result = analyze_proxy_upscale_correlation(
            model=resnet18,
            sample_input=sample_input,
            n_samples=50,
            temperature=temp,
            verbose=False
        )
        resnet_results[temp] = result

        # Create scatter plot for each temperature
        if result['n_valid'] > 2:
            create_correlation_scatter_plot(
                result['proxy_mraps'],
                result['actual_mraps'],
                temp,
                'ResNet18',
                output_dir / f'resnet18_T{temp}_scatter.png'
            )

    # Create temperature comparison
    create_temperature_comparison_plot(
        resnet_results,
        'ResNet18',
        output_dir / 'resnet18_temperature_comparison.png'
    )

    print("\n🔬 Analyzing MobileNetV2...")
    mobilenet_results = {}

    for temp in [1.0]:  # Test single temperature for MobileNet
        print(f"   Testing temperature T={temp}...")
        result = analyze_proxy_upscale_correlation(
            model=mobilenet,
            sample_input=sample_input,
            n_samples=30,
            temperature=temp,
            verbose=False
        )
        mobilenet_results[temp] = result

        if result['n_valid'] > 2:
            create_correlation_scatter_plot(
                result['proxy_mraps'],
                result['actual_mraps'],
                temp,
                'MobileNetV2',
                output_dir / f'mobilenet_T{temp}_scatter.png'
            )

    # Print summary
    print("\n" + "=" * 60)
    print("📊 VISUALIZATION SUMMARY")
    print("=" * 60)

    print("\nResNet18 Results:")
    for temp in sorted(resnet_results.keys()):
        corr = resnet_results[temp]['pearson_corr']
        status = "✅" if corr >= 0.7 else "❌"
        print(f"   T={temp:5.1f}: ρ = {corr:.3f} {status}")

    print("\nMobileNetV2 Results:")
    for temp in sorted(mobilenet_results.keys()):
        corr = mobilenet_results[temp]['pearson_corr']
        status = "✅" if corr >= 0.7 else "❌"
        print(f"   T={temp:5.1f}: ρ = {corr:.3f} {status}")

    # Overall assessment
    all_pass = all(r['pearson_corr'] >= 0.7 for r in resnet_results.values() if r['n_valid'] > 2)

    print("\n" + "=" * 60)
    if all_pass:
        print("✅ SUCCESS: Proxy loss approximates MRAP sufficiently!")
        print("   All correlations meet the ≥0.7 threshold.")
        print("   Can proceed with trainer implementation.")
    else:
        print("❌ FAILURE: Proxy loss does NOT approximate MRAP well!")
        print("   Some correlations are below the 0.7 threshold.")
        print("   Cannot proceed without refinement.")
    print("=" * 60)


if __name__ == "__main__":
    main()