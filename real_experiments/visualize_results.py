#!/usr/bin/env python3
"""
Visualization Script for UPSCALE-Aware Pruning Experiments.

Creates publication-quality plots for:
- Baseline comparison
- Ablation study
- Scaling analysis
- MRAP verification

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-29
"""

import sys
import json
from pathlib import Path
from typing import Dict, List
import numpy as np

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Rectangle
import seaborn as sns

# Configure matplotlib for publication quality
mpl.rcParams['figure.dpi'] = 300
mpl.rcParams['savefig.dpi'] = 300
mpl.rcParams['font.family'] = 'serif'
mpl.rcParams['font.size'] = 10
mpl.rcParams['axes.labelsize'] = 11
mpl.rcParams['axes.titlesize'] = 12
mpl.rcParams['xtick.labelsize'] = 9
mpl.rcParams['ytick.labelsize'] = 9
mpl.rcParams['legend.fontsize'] = 9

sns.set_style("whitegrid")
sns.set_palette("colorblind")

# Add config
sys.path.insert(0, str(Path(__file__).parent))
from config import Paths


def load_results(experiment_name):
    """Load experiment results from JSON file.

    Args:
        experiment_name: Name of experiment (without .json extension)

    Returns:
        dict: Loaded results
    """
    results_file = Paths.EXPERIMENT_RESULTS / f"{experiment_name}_results.json"

    if not results_file.exists():
        print(f"❌ Results file not found: {results_file}")
        return None

    with open(results_file, 'r') as f:
        results = json.load(f)

    return results


def plot_baseline_comparison(results):
    """Plot baseline comparison results.

    Args:
        results: Baseline comparison results dict
    """
    if results is None:
        return

    print("\nGenerating baseline comparison plots...")

    # Convert ratio keys to float if they're strings
    pruning_ratios = sorted([float(k) for k in results.keys()])

    # Prepare data
    methods = list(results[str(pruning_ratios[0])].keys())
    accuracies = {method: [] for method in methods}
    stds = {method: [] for method in methods}

    for ratio in pruning_ratios:
        ratio_key = str(ratio)
        for method in methods:
            accuracies[method].append(results[ratio_key][method]['acc_after_ft_mean'])
            stds[method].append(results[ratio_key][method]['acc_after_ft_std'])

    # Create plot
    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(pruning_ratios))
    width = 0.15

    for i, method in enumerate(methods):
        offset = (i - len(methods)/2 + 0.5) * width
        ax.bar(x + offset, accuracies[method], width,
               yerr=stds[method], label=method, capsize=3)

    ax.set_xlabel('Pruning Ratio')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Baseline Comparison: UPSCALE-Aware vs. State-of-the-Art')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{r:.1%}' for r in pruning_ratios])
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_file = Paths.VISUALIZATION_OUTPUT / 'baseline_comparison.png'
    output_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_file, bbox_inches='tight')
    print(f"  ✅ Saved: {output_file}")
    plt.close()

    # Accuracy drop plot
    fig, ax = plt.subplots(figsize=(8, 5))

    baseline_acc = 74.59  # From config

    for method in methods:
        drops = [baseline_acc - acc for acc in accuracies[method]]
        ax.plot([r*100 for r in pruning_ratios], drops,
                marker='o', label=method, linewidth=2)

    ax.set_xlabel('Pruning Ratio (%)')
    ax.set_ylabel('Accuracy Drop (%)')
    ax.set_title('Accuracy Degradation vs. Pruning Ratio')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_file = Paths.VISUALIZATION_OUTPUT / 'accuracy_drop.png'
    plt.savefig(output_file, bbox_inches='tight')
    print(f"  ✅ Saved: {output_file}")
    plt.close()


def plot_ablation_study(results):
    """Plot ablation study results.

    Args:
        results: Ablation study results dict
    """
    if results is None:
        return

    print("\nGenerating ablation study plots...")

    # Convert ratio keys
    pruning_ratios = sorted([float(k) for k in results.keys()])

    # Get variants
    variants = list(results[str(pruning_ratios[0])].keys())

    # Prepare data
    accuracies = {variant: [] for variant in variants}
    stds = {variant: [] for variant in variants}

    for ratio in pruning_ratios:
        ratio_key = str(ratio)
        for variant in variants:
            accuracies[variant].append(results[ratio_key][variant]['acc_after_ft_mean'])
            stds[variant].append(results[ratio_key][variant]['acc_after_ft_std'])

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(pruning_ratios))
    width = 0.15

    for i, variant in enumerate(variants):
        offset = (i - len(variants)/2 + 0.5) * width
        ax.bar(x + offset, accuracies[variant], width,
               yerr=stds[variant], label=variant, capsize=3)

    ax.set_xlabel('Pruning Ratio')
    ax.set_ylabel('Test Accuracy (%)')
    ax.set_title('Ablation Study: Component Contributions')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{r:.1%}' for r in pruning_ratios])
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_file = Paths.VISUALIZATION_OUTPUT / 'ablation_study.png'
    plt.savefig(output_file, bbox_inches='tight')
    print(f"  ✅ Saved: {output_file}")
    plt.close()


def plot_scaling_analysis(results):
    """Plot scaling analysis results.

    Args:
        results: Scaling analysis results dict
    """
    if results is None:
        return

    print("\nGenerating scaling analysis plots...")

    # Architecture scaling
    if 'architecture_scaling' in results:
        arch_results = results['architecture_scaling']
        architectures = list(arch_results.keys())

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Accuracy plot
        accs = [arch_results[arch]['acc_mean'] for arch in architectures]
        stds = [arch_results[arch]['acc_std'] for arch in architectures]
        ax1.bar(architectures, accs, yerr=stds, capsize=5)
        ax1.set_ylabel('Test Accuracy (%)')
        ax1.set_title('Accuracy across Architectures\n(50% Pruning)')
        ax1.grid(True, alpha=0.3)

        # Parameter count plot
        params_before = [arch_results[arch]['params_before_mean']/1e6 for arch in architectures]
        params_after = [arch_results[arch]['params_after_mean']/1e6 for arch in architectures]

        x = np.arange(len(architectures))
        width = 0.35
        ax2.bar(x - width/2, params_before, width, label='Before Pruning')
        ax2.bar(x + width/2, params_after, width, label='After Pruning')
        ax2.set_xticks(x)
        ax2.set_xticklabels(architectures)
        ax2.set_ylabel('Parameters (Million)')
        ax2.set_title('Parameter Reduction')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        output_file = Paths.VISUALIZATION_OUTPUT / 'architecture_scaling.png'
        plt.savefig(output_file, bbox_inches='tight')
        print(f"  ✅ Saved: {output_file}")
        plt.close()

    # Ratio scaling
    if 'ratio_scaling' in results:
        ratio_results = results['ratio_scaling']
        ratios = sorted([float(k) for k in ratio_results.keys()])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Accuracy vs ratio
        accs = [ratio_results[str(r)]['acc_mean'] for r in ratios]
        stds = [ratio_results[str(r)]['acc_std'] for r in ratios]
        ax1.errorbar([r*100 for r in ratios], accs, yerr=stds,
                     marker='o', capsize=5, linewidth=2)
        ax1.set_xlabel('Pruning Ratio (%)')
        ax1.set_ylabel('Test Accuracy (%)')
        ax1.set_title('Accuracy vs. Pruning Ratio\n(ResNet50)')
        ax1.grid(True, alpha=0.3)

        # Parameter reduction vs ratio
        param_reductions = [ratio_results[str(r)]['param_reduction_mean']*100 for r in ratios]
        ax2.plot([r*100 for r in ratios], param_reductions,
                 marker='s', linewidth=2, color='green')
        ax2.set_xlabel('Pruning Ratio (%)')
        ax2.set_ylabel('Parameter Reduction (%)')
        ax2.set_title('Achieved Parameter Reduction')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        output_file = Paths.VISUALIZATION_OUTPUT / 'ratio_scaling.png'
        plt.savefig(output_file, bbox_inches='tight')
        print(f"  ✅ Saved: {output_file}")
        plt.close()

    # Dataset size scaling
    if 'dataset_size_scaling' in results:
        size_results = results['dataset_size_scaling']
        sizes = sorted([int(k) for k in size_results.keys()])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        # Accuracy vs dataset size
        accs = [size_results[str(s)]['acc_mean'] for s in sizes]
        stds = [size_results[str(s)]['acc_std'] for s in sizes]
        ax1.errorbar([s/1000 for s in sizes], accs, yerr=stds,
                     marker='o', capsize=5, linewidth=2)
        ax1.set_xlabel('Dataset Size (K samples)')
        ax1.set_ylabel('Test Accuracy (%)')
        ax1.set_title('Accuracy vs. Dataset Size\n(50% Pruning)')
        ax1.grid(True, alpha=0.3)

        # Time vs dataset size
        times = [size_results[str(s)]['time_mean'] for s in sizes]
        ax2.plot([s/1000 for s in sizes], times,
                 marker='s', linewidth=2, color='red')
        ax2.set_xlabel('Dataset Size (K samples)')
        ax2.set_ylabel('Training Time (s)')
        ax2.set_title('Computational Cost')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        output_file = Paths.VISUALIZATION_OUTPUT / 'dataset_scaling.png'
        plt.savefig(output_file, bbox_inches='tight')
        print(f"  ✅ Saved: {output_file}")
        plt.close()


def plot_mrap_verification(results):
    """Plot MRAP verification results.

    Args:
        results: MRAP verification results dict
    """
    if results is None:
        return

    print("\nGenerating MRAP verification plots...")

    # Correlation plot
    if 'correlation_test' in results and results['correlation_test']:
        corr_results = results['correlation_test']

        fig, ax = plt.subplots(figsize=(7, 7))

        proxy_losses = np.array(corr_results['proxy_losses'])
        real_mraps = np.array(corr_results['real_mraps'])

        ax.scatter(proxy_losses, real_mraps, alpha=0.6, s=50)

        # Add trend line
        z = np.polyfit(proxy_losses, real_mraps, 1)
        p = np.poly1d(z)
        ax.plot(proxy_losses, p(proxy_losses), "r--", linewidth=2, alpha=0.8)

        ax.set_xlabel('Proxy Loss')
        ax.set_ylabel('Real MRAP (approx.)')
        ax.set_title(f"Proxy Loss vs. Real MRAP Correlation\n"
                     f"Spearman ρ = {corr_results['spearman_rho']:.3f}")
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_file = Paths.VISUALIZATION_OUTPUT / 'mrap_correlation.png'
        plt.savefig(output_file, bbox_inches='tight')
        print(f"  ✅ Saved: {output_file}")
        plt.close()

    # Sensitivity plot
    if 'sensitivity_test' in results:
        sens_results = results['sensitivity_test']

        fig, ax = plt.subplots(figsize=(8, 5))

        channels_removed = sens_results['channels_removed']
        relative_changes = [c * 100 for c in sens_results['relative_changes']]

        ax.plot(channels_removed, relative_changes,
                marker='o', linewidth=2)
        ax.axhline(y=0, color='r', linestyle='--', alpha=0.5)

        ax.set_xlabel('Number of Channels Removed')
        ax.set_ylabel('Relative Change in Proxy Loss (%)')
        ax.set_title('Proxy Loss Sensitivity to Channel Removal')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        output_file = Paths.VISUALIZATION_OUTPUT / 'mrap_sensitivity.png'
        plt.savefig(output_file, bbox_inches='tight')
        print(f"  ✅ Saved: {output_file}")
        plt.close()

    # Ranking consistency plot
    if 'ranking_test' in results:
        rank_results = results['ranking_test']

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Importance comparison
        proxy_imp = np.array(rank_results['proxy_importances'])
        real_imp = np.array(rank_results['real_importances'])

        # Normalize for visualization
        proxy_imp_norm = (proxy_imp - proxy_imp.min()) / (proxy_imp.max() - proxy_imp.min())
        real_imp_norm = (real_imp - real_imp.min()) / (real_imp.max() - real_imp.min())

        ax1.scatter(proxy_imp_norm, real_imp_norm, alpha=0.6, s=50)
        ax1.plot([0, 1], [0, 1], 'r--', alpha=0.5)
        ax1.set_xlabel('Proxy Importance (normalized)')
        ax1.set_ylabel('Real Importance (normalized)')
        ax1.set_title(f'Channel Importance Correlation\n'
                      f'Spearman ρ = {rank_results["spearman_rho"]:.3f}')
        ax1.grid(True, alpha=0.3)

        # Top-K overlap
        if 'top_k_overlaps' in rank_results:
            k_values = sorted([int(k) for k in rank_results['top_k_overlaps'].keys()])
            overlaps = [rank_results['top_k_overlaps'][str(k)] * 100 for k in k_values]

            ax2.bar([f'Top-{k}' for k in k_values], overlaps, color='skyblue')
            ax2.axhline(y=50, color='r', linestyle='--', alpha=0.5, label='Random')
            ax2.set_ylabel('Overlap (%)')
            ax2.set_title('Top-K Channel Overlap')
            ax2.legend()
            ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        output_file = Paths.VISUALIZATION_OUTPUT / 'mrap_ranking.png'
        plt.savefig(output_file, bbox_inches='tight')
        print(f"  ✅ Saved: {output_file}")
        plt.close()


def visualize_all_results():
    """Generate all visualizations."""
    print("="*60)
    print("EXPERIMENT VISUALIZATION")
    print("="*60)

    # Baseline comparison
    print("\n[1/4] Baseline Comparison")
    baseline_results = load_results('baseline_comparison')
    if baseline_results:
        plot_baseline_comparison(baseline_results)

    # Ablation study
    print("\n[2/4] Ablation Study")
    ablation_results = load_results('ablation_study')
    if ablation_results:
        plot_ablation_study(ablation_results)

    # Scaling analysis
    print("\n[3/4] Scaling Analysis")
    scaling_results = load_results('scaling_analysis')
    if scaling_results:
        plot_scaling_analysis(scaling_results)

    # MRAP verification
    print("\n[4/4] MRAP Verification")
    mrap_results = load_results('mrap_verification')
    if mrap_results:
        plot_mrap_verification(mrap_results)

    print("\n" + "="*60)
    print("VISUALIZATION COMPLETE")
    print(f"All plots saved to: {Paths.VISUALIZATION_OUTPUT}")
    print("="*60)


if __name__ == '__main__':
    visualize_all_results()
