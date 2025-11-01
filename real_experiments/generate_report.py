#!/usr/bin/env python3
"""
Report Generation Script for UPSCALE-Aware Pruning Experiments.

Generates a comprehensive markdown report summarizing all experimental results.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-29
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Dict
import numpy as np

# Add config
sys.path.insert(0, str(Path(__file__).parent))
from config import Paths, ModelConfig, ExperimentConfig


def load_results(experiment_name):
    """Load experiment results from JSON file.

    Args:
        experiment_name: Name of experiment (without .json extension)

    Returns:
        dict: Loaded results, or None if file doesn't exist
    """
    results_file = Paths.EXPERIMENT_RESULTS / f"{experiment_name}_results.json"

    if not results_file.exists():
        return None

    with open(results_file, 'r') as f:
        results = json.load(f)

    return results


def format_number(value, precision=2):
    """Format number with specified precision.

    Args:
        value: Number to format
        precision: Decimal precision

    Returns:
        str: Formatted number
    """
    if value is None:
        return "N/A"
    return f"{value:.{precision}f}"


def generate_header():
    """Generate report header.

    Returns:
        str: Markdown header
    """
    return f"""# UPSCALE-Aware Pruning: Experimental Results Report

**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

**Model:** {ModelConfig.MODEL_NAME.upper()} (CIFAR-100)
**Baseline Accuracy:** {ModelConfig.BASELINE_ACCURACY:.2f}%
**Number of Runs per Configuration:** {ExperimentConfig.NUM_RUNS}

---

## Table of Contents

1. [Executive Summary](#executive-summary)
2. [Baseline Comparison](#baseline-comparison)
3. [Ablation Study](#ablation-study)
4. [Scaling Analysis](#scaling-analysis)
5. [MRAP Verification](#mrap-verification)
6. [Conclusions](#conclusions)

---

"""


def generate_baseline_section(results):
    """Generate baseline comparison section.

    Args:
        results: Baseline comparison results

    Returns:
        str: Markdown section
    """
    if results is None:
        return "## Baseline Comparison\n\n**Status:** ❌ Not Available\n\n---\n\n"

    section = "## Baseline Comparison\n\n"
    section += "Comparison of UPSCALE-Aware Pruning against state-of-the-art methods.\n\n"

    # Get pruning ratios and methods
    pruning_ratios = sorted([float(k) for k in results.keys()])
    methods = list(results[str(pruning_ratios[0])].keys())

    # Create results table
    section += "### Results Summary\n\n"
    section += "| Pruning Ratio | " + " | ".join(methods) + " |\n"
    section += "|" + "-" * 15 + "|" + "|".join(["-" * 20 for _ in methods]) + "|\n"

    for ratio in pruning_ratios:
        ratio_key = str(ratio)
        row = f"| {ratio*100:.0f}% |"
        for method in methods:
            acc_mean = results[ratio_key][method]['acc_after_ft_mean']
            acc_std = results[ratio_key][method]['acc_after_ft_std']
            row += f" {acc_mean:.2f}% ± {acc_std:.2f}% |"
        section += row + "\n"

    # Best performing method for each ratio
    section += "\n### Best Performing Method\n\n"
    for ratio in pruning_ratios:
        ratio_key = str(ratio)
        best_method = max(methods, key=lambda m: results[ratio_key][m]['acc_after_ft_mean'])
        best_acc = results[ratio_key][best_method]['acc_after_ft_mean']
        section += f"- **{ratio*100:.0f}% Pruning:** {best_method} ({best_acc:.2f}%)\n"

    section += "\n---\n\n"
    return section


def generate_ablation_section(results):
    """Generate ablation study section.

    Args:
        results: Ablation study results

    Returns:
        str: Markdown section
    """
    if results is None:
        return "## Ablation Study\n\n**Status:** ❌ Not Available\n\n---\n\n"

    section = "## Ablation Study\n\n"
    section += "Analysis of individual component contributions.\n\n"

    # Get pruning ratios and variants
    pruning_ratios = sorted([float(k) for k in results.keys()])
    variants = list(results[str(pruning_ratios[0])].keys())

    # Create results table
    section += "### Results Summary\n\n"
    section += "| Pruning Ratio | " + " | ".join(variants) + " |\n"
    section += "|" + "-" * 15 + "|" + "|".join(["-" * 25 for _ in variants]) + "|\n"

    for ratio in pruning_ratios:
        ratio_key = str(ratio)
        row = f"| {ratio*100:.0f}% |"
        for variant in variants:
            acc_mean = results[ratio_key][variant]['acc_after_ft_mean']
            acc_std = results[ratio_key][variant]['acc_after_ft_std']
            row += f" {acc_mean:.2f}% ± {acc_std:.2f}% |"
        section += row + "\n"

    # Component contribution analysis
    section += "\n### Component Contributions\n\n"

    # Compare Full vs. No Proxy Loss
    if 'Full UPSCALE-Aware' in variants and 'No Proxy Loss' in variants:
        section += "**Proxy Loss Contribution:**\n"
        for ratio in pruning_ratios:
            ratio_key = str(ratio)
            full_acc = results[ratio_key]['Full UPSCALE-Aware']['acc_after_ft_mean']
            no_proxy_acc = results[ratio_key]['No Proxy Loss']['acc_after_ft_mean']
            contribution = full_acc - no_proxy_acc
            section += f"- {ratio*100:.0f}% Pruning: {contribution:+.2f}%\n"
        section += "\n"

    # Compare Full vs. No Saliency
    if 'Full UPSCALE-Aware' in variants and 'No Saliency' in variants:
        section += "**Saliency Contribution:**\n"
        for ratio in pruning_ratios:
            ratio_key = str(ratio)
            full_acc = results[ratio_key]['Full UPSCALE-Aware']['acc_after_ft_mean']
            no_sal_acc = results[ratio_key]['No Saliency']['acc_after_ft_mean']
            contribution = full_acc - no_sal_acc
            section += f"- {ratio*100:.0f}% Pruning: {contribution:+.2f}%\n"
        section += "\n"

    section += "\n---\n\n"
    return section


def generate_scaling_section(results):
    """Generate scaling analysis section.

    Args:
        results: Scaling analysis results

    Returns:
        str: Markdown section
    """
    if results is None:
        return "## Scaling Analysis\n\n**Status:** ❌ Not Available\n\n---\n\n"

    section = "## Scaling Analysis\n\n"

    # Architecture scaling
    if 'architecture_scaling' in results:
        arch_results = results['architecture_scaling']
        section += "### Architecture Scaling\n\n"
        section += "Performance across different model architectures (50% pruning):\n\n"
        section += "| Architecture | Accuracy | Parameters (M) | Reduction |\n"
        section += "|--------------|----------|----------------|----------|\n"

        for arch in arch_results.keys():
            acc = arch_results[arch]['acc_mean']
            acc_std = arch_results[arch]['acc_std']
            params_after = arch_results[arch]['params_after_mean'] / 1e6
            reduction = arch_results[arch]['param_reduction_mean'] * 100
            section += f"| {arch.upper()} | {acc:.2f}% ± {acc_std:.2f}% | {params_after:.2f}M | {reduction:.1f}% |\n"

        section += "\n"

    # Ratio scaling
    if 'ratio_scaling' in results:
        ratio_results = results['ratio_scaling']
        section += "### Pruning Ratio Scaling\n\n"
        section += "Performance across different pruning ratios (ResNet50):\n\n"
        section += "| Pruning Ratio | Accuracy | Param Reduction | Time (s) |\n"
        section += "|---------------|----------|-----------------|----------|\n"

        ratios = sorted([float(k) for k in ratio_results.keys()])
        for ratio in ratios:
            ratio_key = str(ratio)
            acc = ratio_results[ratio_key]['acc_mean']
            acc_std = ratio_results[ratio_key]['acc_std']
            reduction = ratio_results[ratio_key]['param_reduction_mean'] * 100
            time = ratio_results[ratio_key]['time_mean']
            section += f"| {ratio*100:.0f}% | {acc:.2f}% ± {acc_std:.2f}% | {reduction:.1f}% | {time:.1f} |\n"

        section += "\n"

    # Dataset size scaling
    if 'dataset_size_scaling' in results:
        size_results = results['dataset_size_scaling']
        section += "### Dataset Size Scaling\n\n"
        section += "Performance with different training set sizes (50% pruning):\n\n"
        section += "| Dataset Size | Accuracy | Time (s) |\n"
        section += "|--------------|----------|----------|\n"

        sizes = sorted([int(k) for k in size_results.keys()])
        for size in sizes:
            size_key = str(size)
            acc = size_results[size_key]['acc_mean']
            acc_std = size_results[size_key]['acc_std']
            time = size_results[size_key]['time_mean']
            section += f"| {size:,} | {acc:.2f}% ± {acc_std:.2f}% | {time:.1f} |\n"

        section += "\n"

    section += "\n---\n\n"
    return section


def generate_mrap_section(results):
    """Generate MRAP verification section.

    Args:
        results: MRAP verification results

    Returns:
        str: Markdown section
    """
    if results is None:
        return "## MRAP Verification\n\n**Status:** ❌ Not Available\n\n---\n\n"

    section = "## MRAP Verification\n\n"
    section += "Validation of proxy loss correlation with real MRAP.\n\n"

    # Correlation test
    if 'correlation_test' in results and results['correlation_test']:
        corr_results = results['correlation_test']
        section += "### Correlation Test\n\n"
        section += f"- **Spearman ρ:** {corr_results['spearman_rho']:.4f} (p={corr_results['spearman_p']:.4e})\n"
        section += f"- **Kendall τ:** {corr_results['kendall_tau']:.4f} (p={corr_results['kendall_p']:.4e})\n"
        section += f"- **Pearson r:** {corr_results['pearson_r']:.4f}\n\n"

        if corr_results['spearman_rho'] > 0.7:
            section += "**Assessment:** ✅ Strong correlation between proxy loss and MRAP\n\n"
        elif corr_results['spearman_rho'] > 0.5:
            section += "**Assessment:** ⚠️ Moderate correlation between proxy loss and MRAP\n\n"
        else:
            section += "**Assessment:** ❌ Weak correlation between proxy loss and MRAP\n\n"

    # Sensitivity test
    if 'sensitivity_test' in results:
        sens_results = results['sensitivity_test']
        avg_change = np.mean(sens_results['relative_changes'][1:])
        section += "### Sensitivity Analysis\n\n"
        section += f"- **Average proxy loss change:** {avg_change*100:+.2f}% per channel removed\n"

        if avg_change > 0:
            section += "- **Assessment:** ✅ Proxy loss increases as expected when channels removed\n\n"
        else:
            section += "- **Assessment:** ❌ Unexpected proxy loss behavior\n\n"

    # Ranking test
    if 'ranking_test' in results:
        rank_results = results['ranking_test']
        section += "### Ranking Consistency\n\n"
        section += f"- **Spearman ρ:** {rank_results['spearman_rho']:.4f} (p={rank_results['spearman_p']:.4e})\n"
        section += f"- **Kendall τ:** {rank_results['kendall_tau']:.4f} (p={rank_results['kendall_p']:.4e})\n\n"

        if 'top_k_overlaps' in rank_results:
            section += "**Top-K Overlap:**\n"
            for k, overlap in rank_results['top_k_overlaps'].items():
                section += f"- Top-{k}: {overlap*100:.1f}%\n"
            section += "\n"

        if rank_results['spearman_rho'] > 0.7:
            section += "**Assessment:** ✅ Strong ranking consistency\n\n"
        elif rank_results['spearman_rho'] > 0.5:
            section += "**Assessment:** ⚠️ Moderate ranking consistency\n\n"
        else:
            section += "**Assessment:** ❌ Weak ranking consistency\n\n"

    section += "\n---\n\n"
    return section


def generate_conclusions():
    """Generate conclusions section.

    Returns:
        str: Markdown section
    """
    section = "## Conclusions\n\n"
    section += "### Key Findings\n\n"
    section += "1. **Baseline Performance:** [To be filled based on results]\n"
    section += "2. **Component Contributions:** [To be filled based on ablation study]\n"
    section += "3. **Scalability:** [To be filled based on scaling analysis]\n"
    section += "4. **MRAP Correlation:** [To be filled based on verification]\n\n"
    section += "### Recommendations\n\n"
    section += "1. [Recommendation 1]\n"
    section += "2. [Recommendation 2]\n"
    section += "3. [Recommendation 3]\n\n"
    section += "### Future Work\n\n"
    section += "1. [Future direction 1]\n"
    section += "2. [Future direction 2]\n"
    section += "3. [Future direction 3]\n\n"
    section += "---\n\n"
    return section


def generate_report():
    """Generate complete experimental report."""
    print("="*60)
    print("REPORT GENERATION")
    print("="*60)

    # Load all results
    print("\nLoading experimental results...")
    baseline_results = load_results('baseline_comparison')
    ablation_results = load_results('ablation_study')
    scaling_results = load_results('scaling_analysis')
    mrap_results = load_results('mrap_verification')

    # Generate report sections
    print("Generating report sections...")
    report = ""
    report += generate_header()
    report += generate_baseline_section(baseline_results)
    report += generate_ablation_section(ablation_results)
    report += generate_scaling_section(scaling_results)
    report += generate_mrap_section(mrap_results)
    report += generate_conclusions()

    # Add footer
    report += f"""---

**Report Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

**Experiment Configuration:**
- Model: {ModelConfig.MODEL_NAME}
- Dataset: CIFAR-100
- Baseline Accuracy: {ModelConfig.BASELINE_ACCURACY:.2f}%
- Runs per Configuration: {ExperimentConfig.NUM_RUNS}
- Device: {ExperimentConfig.DEVICE.upper()}

"""

    # Save report
    output_file = Paths.EXPERIMENT_RESULTS / 'EXPERIMENTAL_REPORT.md'
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        f.write(report)

    print(f"\n{'='*60}")
    print("REPORT GENERATION COMPLETE")
    print(f"Report saved to: {output_file}")
    print(f"{'='*60}")

    # Print summary
    print("\n" + "="*60)
    print("EXPERIMENT STATUS SUMMARY")
    print("="*60)
    print(f"Baseline Comparison: {'✅ Available' if baseline_results else '❌ Not Available'}")
    print(f"Ablation Study:      {'✅ Available' if ablation_results else '❌ Not Available'}")
    print(f"Scaling Analysis:    {'✅ Available' if scaling_results else '❌ Not Available'}")
    print(f"MRAP Verification:   {'✅ Available' if mrap_results else '❌ Not Available'}")
    print("="*60)

    return output_file


if __name__ == '__main__':
    generate_report()
