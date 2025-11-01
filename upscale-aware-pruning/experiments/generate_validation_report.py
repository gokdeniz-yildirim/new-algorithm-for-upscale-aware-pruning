"""
Generate comprehensive validation report for proxy-UPSCALE correlation.

This script runs extensive validation tests and generates a detailed report
documenting the correlation between our proxy loss and UPSCALE's MRAP.

CRITICAL: This report determines if we can proceed with the approach.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch
import numpy as np
import torchvision
from torchvision import transforms
import json
from datetime import datetime
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

from upscale_aware.validation import (
    analyze_proxy_upscale_correlation,
    validate_proxy_loss_approximation,
    compute_actual_upscale_mrap
)
from upscale_aware.utils import extract_consumer_connections
from upscale_aware.proxy_loss import ProxyLossModule


def test_correlation_with_different_gamma_distributions(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    A: torch.Tensor,
    n_channels: int
) -> Dict:
    """Test correlation with different gamma value distributions.

    Args:
        model: Neural network model
        sample_input: Sample input
        A: Consumer connection matrix
        n_channels: Number of channels

    Returns:
        Dict with correlation results for each distribution
    """
    results = {}

    # Random uniform distribution
    print("   Testing random uniform gamma...")
    proxy_loss_module = ProxyLossModule(num_channels=n_channels, default_temperature=1.0)
    proxy_mraps = []
    actual_mraps = []

    for _ in range(30):
        gamma = torch.rand(n_channels)
        proxy_mrap = -proxy_loss_module(gamma, A, temperature=1.0).item()
        proxy_mraps.append(proxy_mrap)

        mask = (gamma > 0.5).float()
        actual_mrap = compute_actual_upscale_mrap(model, sample_input, mask, A)
        actual_mraps.append(actual_mrap)

    from scipy.stats import pearsonr, spearmanr
    pearson_corr, pearson_p = pearsonr(proxy_mraps, actual_mraps)
    spearman_corr, spearman_p = spearmanr(proxy_mraps, actual_mraps)

    results['uniform'] = {
        'pearson': pearson_corr,
        'spearman': spearman_corr,
        'p_value': pearson_p
    }

    # Bimodal distribution (simulating learned gamma)
    print("   Testing bimodal gamma (learned-like)...")
    proxy_mraps = []
    actual_mraps = []

    for _ in range(30):
        # Create bimodal distribution
        gamma = torch.zeros(n_channels)
        important_channels = torch.rand(n_channels) > 0.7
        gamma[important_channels] = torch.rand(important_channels.sum()) * 0.3 + 0.7
        gamma[~important_channels] = torch.rand((~important_channels).sum()) * 0.3

        proxy_mrap = -proxy_loss_module(gamma, A, temperature=1.0).item()
        proxy_mraps.append(proxy_mrap)

        mask = (gamma > 0.5).float()
        actual_mrap = compute_actual_upscale_mrap(model, sample_input, mask, A)
        actual_mraps.append(actual_mrap)

    pearson_corr, pearson_p = pearsonr(proxy_mraps, actual_mraps)
    spearman_corr, spearman_p = spearmanr(proxy_mraps, actual_mraps)

    results['bimodal'] = {
        'pearson': pearson_corr,
        'spearman': spearman_corr,
        'p_value': pearson_p
    }

    # Extreme values (binary-like)
    print("   Testing extreme gamma values...")
    proxy_mraps = []
    actual_mraps = []

    for _ in range(30):
        # Create extreme values
        gamma = torch.zeros(n_channels)
        keep_mask = torch.rand(n_channels) > 0.5
        gamma[keep_mask] = 0.99
        gamma[~keep_mask] = 0.01

        proxy_mrap = -proxy_loss_module(gamma, A, temperature=1.0).item()
        proxy_mraps.append(proxy_mrap)

        mask = (gamma > 0.5).float()
        actual_mrap = compute_actual_upscale_mrap(model, sample_input, mask, A)
        actual_mraps.append(actual_mrap)

    pearson_corr, pearson_p = pearsonr(proxy_mraps, actual_mraps)
    spearman_corr, spearman_p = spearmanr(proxy_mraps, actual_mraps)

    results['extreme'] = {
        'pearson': pearson_corr,
        'spearman': spearman_corr,
        'p_value': pearson_p
    }

    return results


def generate_validation_report(
    output_path: Path = Path("experiments/outputs/validation_report.json")
):
    """Generate comprehensive validation report.

    Args:
        output_path: Path to save the report
    """
    report = {
        'timestamp': datetime.now().isoformat(),
        'framework': 'UPSCALE-Aware Pruning',
        'critical_threshold': 0.7,
        'models': {},
        'summary': {},
        'decision': None
    }

    # Load models
    print("\n🔧 Loading models for validation...")
    models = {
        'ResNet18': torchvision.models.resnet18(pretrained=True),
        'MobileNetV2': torchvision.models.mobilenet_v2(pretrained=True)
    }

    for name, model in models.items():
        model.eval()

    # Load sample data
    print("📊 Loading test data...")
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

    # Test each model
    for model_name, model in models.items():
        print(f"\n{'='*60}")
        print(f"🔬 VALIDATING {model_name}")
        print(f"{'='*60}")

        # Extract consumer connections
        A = extract_consumer_connections(model, sample_input)
        n_channels = A.shape[1]

        report['models'][model_name] = {
            'n_channels': n_channels,
            'n_consumers': A.shape[0],
            'tests': {}
        }

        # Test 1: Different temperatures
        print("\n📌 Test 1: Temperature Analysis")
        temperatures = [0.1, 0.5, 1.0, 5.0, 10.0]
        temp_results = {}

        for temp in temperatures:
            print(f"   Temperature T={temp}...")
            result = analyze_proxy_upscale_correlation(
                model=model,
                sample_input=sample_input,
                n_samples=30,
                temperature=temp,
                verbose=False
            )
            temp_results[temp] = {
                'pearson': result['pearson_corr'],
                'spearman': result['spearman_corr'],
                'p_value': result['p_value'],
                'rmse': result['rmse'],
                'n_valid': result['n_valid']
            }

        report['models'][model_name]['tests']['temperature_analysis'] = temp_results

        # Find best temperature
        best_temp = max(temp_results.keys(), key=lambda t: temp_results[t]['pearson'])
        best_corr = temp_results[best_temp]['pearson']
        report['models'][model_name]['best_temperature'] = best_temp
        report['models'][model_name]['best_correlation'] = best_corr

        # Test 2: Different pruning ratios
        print("\n📌 Test 2: Pruning Ratio Analysis")
        pruning_ratios = [0.3, 0.5, 0.7]
        ratio_results = {}

        proxy_loss_module = ProxyLossModule(num_channels=n_channels, default_temperature=1.0)

        for ratio in pruning_ratios:
            print(f"   Pruning ratio {ratio}...")
            proxy_mraps = []
            actual_mraps = []

            for _ in range(20):
                gamma = torch.rand(n_channels)
                threshold = torch.quantile(gamma, ratio)
                gamma = torch.where(gamma > threshold, gamma, torch.ones_like(gamma) * 0.01)

                proxy_mrap = -proxy_loss_module(gamma, A, temperature=1.0).item()
                proxy_mraps.append(proxy_mrap)

                mask = (gamma > threshold).float()
                actual_mrap = compute_actual_upscale_mrap(model, sample_input, mask, A)
                actual_mraps.append(actual_mrap)

            from scipy.stats import pearsonr, spearmanr
            if len(proxy_mraps) > 2:
                pearson_corr, pearson_p = pearsonr(proxy_mraps, actual_mraps)
                spearman_corr, _ = spearmanr(proxy_mraps, actual_mraps)
            else:
                pearson_corr = spearman_corr = pearson_p = 0.0

            ratio_results[ratio] = {
                'pearson': pearson_corr,
                'spearman': spearman_corr,
                'p_value': pearson_p
            }

        report['models'][model_name]['tests']['pruning_ratio_analysis'] = ratio_results

        # Test 3: Different gamma distributions
        print("\n📌 Test 3: Gamma Distribution Analysis")
        distribution_results = test_correlation_with_different_gamma_distributions(
            model, sample_input, A, n_channels
        )
        report['models'][model_name]['tests']['gamma_distribution_analysis'] = distribution_results

        # Model summary
        all_correlations = []
        for test_results in report['models'][model_name]['tests'].values():
            if isinstance(test_results, dict):
                for result in test_results.values():
                    if isinstance(result, dict) and 'pearson' in result:
                        all_correlations.append(result['pearson'])

        report['models'][model_name]['summary'] = {
            'min_correlation': min(all_correlations) if all_correlations else 0,
            'max_correlation': max(all_correlations) if all_correlations else 0,
            'mean_correlation': np.mean(all_correlations) if all_correlations else 0,
            'pass_rate': sum(1 for c in all_correlations if c >= 0.7) / len(all_correlations) if all_correlations else 0
        }

    # Overall summary
    all_pass = True
    total_tests = 0
    passed_tests = 0

    for model_data in report['models'].values():
        for test_results in model_data['tests'].values():
            if isinstance(test_results, dict):
                for result in test_results.values():
                    if isinstance(result, dict) and 'pearson' in result:
                        total_tests += 1
                        if result['pearson'] >= 0.7:
                            passed_tests += 1
                        else:
                            all_pass = False

    report['summary'] = {
        'total_tests': total_tests,
        'passed_tests': passed_tests,
        'pass_rate': passed_tests / total_tests if total_tests > 0 else 0,
        'all_pass': all_pass
    }

    # Final decision
    if all_pass:
        report['decision'] = "PROCEED"
        report['recommendation'] = "Proxy loss successfully approximates UPSCALE MRAP. Can proceed with trainer implementation."
    else:
        report['decision'] = "REFINE"
        report['recommendation'] = "Proxy loss does not sufficiently approximate UPSCALE MRAP. Need to refine formulation."

    # Save report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print("📊 VALIDATION REPORT SUMMARY")
    print("=" * 60)

    for model_name, model_data in report['models'].items():
        print(f"\n{model_name}:")
        print(f"   Best Temperature: T={model_data['best_temperature']}")
        print(f"   Best Correlation: ρ={model_data['best_correlation']:.3f}")
        print(f"   Min Correlation:  ρ={model_data['summary']['min_correlation']:.3f}")
        print(f"   Mean Correlation: ρ={model_data['summary']['mean_correlation']:.3f}")
        print(f"   Pass Rate: {model_data['summary']['pass_rate']*100:.1f}%")

    print("\n" + "=" * 60)
    print("OVERALL ASSESSMENT")
    print("=" * 60)
    print(f"Total Tests: {report['summary']['total_tests']}")
    print(f"Passed Tests: {report['summary']['passed_tests']}")
    print(f"Pass Rate: {report['summary']['pass_rate']*100:.1f}%")

    print("\n" + "=" * 60)
    if report['decision'] == "PROCEED":
        print("✅ DECISION: PROCEED WITH IMPLEMENTATION")
        print("   " + report['recommendation'])
    else:
        print("❌ DECISION: NEEDS REFINEMENT")
        print("   " + report['recommendation'])
    print("=" * 60)

    print(f"\n📄 Full report saved to: {output_path}")

    return report


def main():
    """Run comprehensive validation and generate report."""
    print("=" * 60)
    print("🔬 COMPREHENSIVE PROXY-UPSCALE VALIDATION")
    print("=" * 60)
    print("This will take several minutes...")

    report = generate_validation_report()

    # Create markdown version of report
    markdown_path = Path("experiments/outputs/validation_report.md")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)

    with open(markdown_path, 'w') as f:
        f.write("# UPSCALE-Aware Pruning Validation Report\n\n")
        f.write(f"Generated: {report['timestamp']}\n\n")
        f.write(f"## Critical Threshold: ρ ≥ {report['critical_threshold']}\n\n")

        f.write("## Model Results\n\n")
        for model_name, model_data in report['models'].items():
            f.write(f"### {model_name}\n\n")
            f.write(f"- **Channels**: {model_data['n_channels']}\n")
            f.write(f"- **Consumers**: {model_data['n_consumers']}\n")
            f.write(f"- **Best Temperature**: T={model_data['best_temperature']}\n")
            f.write(f"- **Best Correlation**: ρ={model_data['best_correlation']:.3f}\n")
            f.write(f"- **Pass Rate**: {model_data['summary']['pass_rate']*100:.1f}%\n\n")

        f.write(f"## Decision: **{report['decision']}**\n\n")
        f.write(f"{report['recommendation']}\n")

    print(f"📄 Markdown report saved to: {markdown_path}")


if __name__ == "__main__":
    main()