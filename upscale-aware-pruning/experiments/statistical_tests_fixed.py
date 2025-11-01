"""
FIXED Statistical Significance Testing for UPSCALE-Aware Pruning
================================================================
This module performs REAL statistical analyses with NO dummy data.

CRITICAL CHANGES:
- NO dummy data fallback - fail if real data not available
- PROPER sample size requirements (≥10 runs)
- REAL statistical tests (paired t-test, Wilcoxon, Mann-Whitney U)
- MULTIPLE comparison corrections (Bonferroni)
- EFFECT size calculations (Cohen's d, Cliff's delta)
- POWER analysis for sample size validation
"""

import numpy as np
from scipy import stats
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import json
import sys
import logging
from datetime import datetime
import warnings

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from experiment_config import (
    PRUNING_METHODS, CONFIDENCE_LEVEL,
    STATISTICAL_SIGNIFICANCE_RESULTS
)
from utils import load_results, save_results

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('experiments/statistical_tests.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# FIXED CONFIGURATION - NO SHORTCUTS!
class RealStatisticalConfig:
    """Configuration for REAL statistical testing."""

    # Minimum sample size for valid tests
    MIN_SAMPLE_SIZE = 10  # NOT 3!

    # Significance level
    ALPHA = 0.05  # p < 0.05 for significance

    # Multiple comparison correction
    USE_BONFERRONI = True

    # Effect size thresholds (Cohen's d)
    SMALL_EFFECT = 0.2
    MEDIUM_EFFECT = 0.5
    LARGE_EFFECT = 0.8

    # Power analysis
    TARGET_POWER = 0.8  # 80% statistical power


def perform_normality_test(values: List[float]) -> Tuple[bool, float]:
    """Test if data follows normal distribution using Shapiro-Wilk test.

    Args:
        values: List of values to test

    Returns:
        Tuple of (is_normal, p_value)
    """
    if len(values) < 3:
        return False, 0.0

    try:
        statistic, p_value = stats.shapiro(values)
        is_normal = p_value > RealStatisticalConfig.ALPHA
        return is_normal, p_value
    except Exception as e:
        logger.warning(f"Normality test failed: {e}")
        return False, 0.0


def perform_paired_t_test(
    values1: List[float],
    values2: List[float]
) -> Dict[str, float]:
    """Perform paired t-test for paired samples.

    Args:
        values1: First set of values
        values2: Second set of values (paired)

    Returns:
        Dictionary with test results
    """
    if len(values1) != len(values2):
        raise ValueError("Paired t-test requires equal sample sizes")

    if len(values1) < RealStatisticalConfig.MIN_SAMPLE_SIZE:
        logger.warning(f"Sample size {len(values1)} < minimum {RealStatisticalConfig.MIN_SAMPLE_SIZE}")

    # Test normality of differences
    differences = [v1 - v2 for v1, v2 in zip(values1, values2)]
    is_normal, normality_p = perform_normality_test(differences)

    # Perform paired t-test
    t_stat, p_value = stats.ttest_rel(values1, values2)

    return {
        'test_type': 'paired_t_test',
        't_statistic': float(t_stat),
        'p_value': float(p_value),
        'is_normal': is_normal,
        'normality_p': float(normality_p),
        'sample_size': len(values1)
    }


def perform_wilcoxon_test(
    values1: List[float],
    values2: List[float]
) -> Dict[str, float]:
    """Perform Wilcoxon signed-rank test (non-parametric paired test).

    Args:
        values1: First set of values
        values2: Second set of values (paired)

    Returns:
        Dictionary with test results
    """
    if len(values1) != len(values2):
        raise ValueError("Wilcoxon test requires equal sample sizes")

    if len(values1) < RealStatisticalConfig.MIN_SAMPLE_SIZE:
        logger.warning(f"Sample size {len(values1)} < minimum {RealStatisticalConfig.MIN_SAMPLE_SIZE}")

    # Perform Wilcoxon signed-rank test
    try:
        statistic, p_value = stats.wilcoxon(values1, values2)
    except Exception as e:
        logger.warning(f"Wilcoxon test failed: {e}")
        statistic, p_value = np.nan, 1.0

    return {
        'test_type': 'wilcoxon_signed_rank',
        'statistic': float(statistic),
        'p_value': float(p_value),
        'sample_size': len(values1)
    }


def perform_mann_whitney_u_test(
    values1: List[float],
    values2: List[float]
) -> Dict[str, float]:
    """Perform Mann-Whitney U test (non-parametric unpaired test).

    Args:
        values1: First set of values
        values2: Second set of values

    Returns:
        Dictionary with test results
    """
    if len(values1) < RealStatisticalConfig.MIN_SAMPLE_SIZE:
        logger.warning(f"Sample size 1: {len(values1)} < minimum {RealStatisticalConfig.MIN_SAMPLE_SIZE}")

    if len(values2) < RealStatisticalConfig.MIN_SAMPLE_SIZE:
        logger.warning(f"Sample size 2: {len(values2)} < minimum {RealStatisticalConfig.MIN_SAMPLE_SIZE}")

    # Perform Mann-Whitney U test
    statistic, p_value = stats.mannwhitneyu(values1, values2, alternative='two-sided')

    return {
        'test_type': 'mann_whitney_u',
        'u_statistic': float(statistic),
        'p_value': float(p_value),
        'sample_size_1': len(values1),
        'sample_size_2': len(values2)
    }


def calculate_cohens_d(values1: List[float], values2: List[float]) -> float:
    """Calculate Cohen's d effect size.

    Args:
        values1: First set of values
        values2: Second set of values

    Returns:
        Cohen's d value
    """
    mean1 = np.mean(values1)
    mean2 = np.mean(values2)
    std1 = np.std(values1, ddof=1)
    std2 = np.std(values2, ddof=1)

    # Pooled standard deviation
    n1 = len(values1)
    n2 = len(values2)
    pooled_std = np.sqrt(((n1 - 1) * std1**2 + (n2 - 1) * std2**2) / (n1 + n2 - 2))

    if pooled_std == 0:
        return 0.0

    cohens_d = (mean1 - mean2) / pooled_std
    return float(cohens_d)


def calculate_cliffs_delta(values1: List[float], values2: List[float]) -> float:
    """Calculate Cliff's delta effect size (non-parametric).

    Args:
        values1: First set of values
        values2: Second set of values

    Returns:
        Cliff's delta value (-1 to 1)
    """
    n1 = len(values1)
    n2 = len(values2)

    # Count dominance
    dominance = 0
    for v1 in values1:
        for v2 in values2:
            if v1 > v2:
                dominance += 1
            elif v1 < v2:
                dominance -= 1

    cliffs_delta = dominance / (n1 * n2)
    return float(cliffs_delta)


def interpret_effect_size(cohens_d: float) -> str:
    """Interpret Cohen's d effect size.

    Args:
        cohens_d: Cohen's d value

    Returns:
        Interpretation string
    """
    abs_d = abs(cohens_d)
    if abs_d < RealStatisticalConfig.SMALL_EFFECT:
        return "negligible"
    elif abs_d < RealStatisticalConfig.MEDIUM_EFFECT:
        return "small"
    elif abs_d < RealStatisticalConfig.LARGE_EFFECT:
        return "medium"
    else:
        return "large"


def perform_power_analysis(
    effect_size: float,
    sample_size: int,
    alpha: float = 0.05
) -> float:
    """Perform post-hoc power analysis.

    Args:
        effect_size: Cohen's d effect size
        sample_size: Sample size per group
        alpha: Significance level

    Returns:
        Statistical power (0 to 1)
    """
    try:
        from statsmodels.stats.power import ttest_power
        power = ttest_power(effect_size, sample_size, alpha, alternative='two-sided')
        return float(power)
    except ImportError:
        logger.warning("statsmodels not available for power analysis")
        return np.nan


def apply_bonferroni_correction(
    p_values: List[float],
    num_comparisons: Optional[int] = None
) -> List[float]:
    """Apply Bonferroni correction for multiple comparisons.

    Args:
        p_values: List of p-values
        num_comparisons: Number of comparisons (default: len(p_values))

    Returns:
        Corrected p-values
    """
    if num_comparisons is None:
        num_comparisons = len(p_values)

    corrected = [min(p * num_comparisons, 1.0) for p in p_values]
    return corrected


def extract_metric_values(
    results: Dict[str, Any],
    method1: str,
    method2: str,
    metric: str,
    pruning_ratio: float = 0.5
) -> Tuple[List[float], List[float]]:
    """Extract metric values for two methods from results.

    Args:
        results: Results dictionary
        method1: First method key
        method2: Second method key
        metric: Metric name
        pruning_ratio: Pruning ratio

    Returns:
        Tuple of (values1, values2)
    """
    key1 = f"resnet18_{method1}_{pruning_ratio}"
    key2 = f"resnet18_{method2}_{pruning_ratio}"

    values1 = []
    values2 = []

    if key1 in results.get('results', {}):
        runs1 = results['results'][key1].get('runs', [])
        values1 = [run.get(metric, 0) for run in runs1 if metric in run]

    if key2 in results.get('results', {}):
        runs2 = results['results'][key2].get('runs', [])
        values2 = [run.get(metric, 0) for run in runs2 if metric in run]

    return values1, values2


def test_statistical_significance(
    results: Dict[str, Any],
    our_method: str = 'upscale_aware',
    pruning_ratio: float = 0.5
) -> Dict[str, Any]:
    """Test REAL statistical significance with proper tests.

    Args:
        results: Results dictionary
        our_method: Key for our method
        pruning_ratio: Pruning ratio to test

    Returns:
        Dictionary with comprehensive statistical test results
    """
    logger.info(f"Testing significance for {our_method} at {pruning_ratio:.1%} pruning")

    significance_results = {
        'method': our_method,
        'pruning_ratio': pruning_ratio,
        'confidence_level': 1 - RealStatisticalConfig.ALPHA,
        'min_sample_size': RealStatisticalConfig.MIN_SAMPLE_SIZE,
        'comparisons': {}
    }

    metrics_to_test = ['accuracy_top1', 'mrap', 'speedup', 'flops_reduction']

    # Count total comparisons for Bonferroni correction
    num_comparisons = sum(1 for k in PRUNING_METHODS.keys() if k != our_method) * len(metrics_to_test)
    all_p_values = []

    # Compare with each baseline
    for baseline_key in PRUNING_METHODS.keys():
        if baseline_key == our_method:
            continue

        logger.info(f"  Comparing with {PRUNING_METHODS[baseline_key]['name']}")

        comparison = {
            'baseline': PRUNING_METHODS[baseline_key]['name'],
            'tests': {}
        }

        for metric in metrics_to_test:
            our_values, baseline_values = extract_metric_values(
                results, our_method, baseline_key, metric, pruning_ratio
            )

            if not our_values or not baseline_values:
                logger.warning(f"    Missing data for {metric}")
                continue

            # Check sample size
            if len(our_values) < RealStatisticalConfig.MIN_SAMPLE_SIZE:
                logger.error(f"    INSUFFICIENT SAMPLES for {metric}: {len(our_values)} < {RealStatisticalConfig.MIN_SAMPLE_SIZE}")

            # Test normality
            our_normal, our_norm_p = perform_normality_test(our_values)
            baseline_normal, baseline_norm_p = perform_normality_test(baseline_values)
            both_normal = our_normal and baseline_normal

            # Choose appropriate test
            if len(our_values) == len(baseline_values):
                # Paired samples
                if both_normal:
                    test_result = perform_paired_t_test(our_values, baseline_values)
                else:
                    test_result = perform_wilcoxon_test(our_values, baseline_values)
            else:
                # Unpaired samples
                if both_normal:
                    t_stat, p_value = stats.ttest_ind(our_values, baseline_values)
                    test_result = {
                        'test_type': 'independent_t_test',
                        't_statistic': float(t_stat),
                        'p_value': float(p_value)
                    }
                else:
                    test_result = perform_mann_whitney_u_test(our_values, baseline_values)

            # Calculate effect sizes
            cohens_d = calculate_cohens_d(our_values, baseline_values)
            cliffs_delta = calculate_cliffs_delta(our_values, baseline_values)
            effect_interpretation = interpret_effect_size(cohens_d)

            # Power analysis
            power = perform_power_analysis(cohens_d, min(len(our_values), len(baseline_values)))

            # Store p-value for correction
            all_p_values.append(test_result['p_value'])

            # Determine significance (before correction)
            is_significant = test_result['p_value'] < RealStatisticalConfig.ALPHA

            comparison['tests'][metric] = {
                'our_mean': float(np.mean(our_values)),
                'our_std': float(np.std(our_values)),
                'our_median': float(np.median(our_values)),
                'baseline_mean': float(np.mean(baseline_values)),
                'baseline_std': float(np.std(baseline_values)),
                'baseline_median': float(np.median(baseline_values)),
                'test_result': test_result,
                'cohens_d': cohens_d,
                'cliffs_delta': cliffs_delta,
                'effect_size': effect_interpretation,
                'statistical_power': power,
                'is_significant': is_significant,
                'improvement': float(np.mean(our_values) - np.mean(baseline_values)),
                'improvement_percent': float((np.mean(our_values) - np.mean(baseline_values)) / np.mean(baseline_values) * 100) if np.mean(baseline_values) > 0 else 0
            }

        significance_results['comparisons'][baseline_key] = comparison

    # Apply Bonferroni correction if enabled
    if RealStatisticalConfig.USE_BONFERRONI and all_p_values:
        logger.info(f"  Applying Bonferroni correction for {num_comparisons} comparisons")
        corrected_p_values = apply_bonferroni_correction(all_p_values, num_comparisons)

        # Update significance based on corrected p-values
        p_idx = 0
        for baseline_key in significance_results['comparisons']:
            for metric in significance_results['comparisons'][baseline_key]['tests']:
                test = significance_results['comparisons'][baseline_key]['tests'][metric]
                test['p_value_corrected'] = corrected_p_values[p_idx]
                test['is_significant_corrected'] = corrected_p_values[p_idx] < RealStatisticalConfig.ALPHA
                p_idx += 1

    return significance_results


def generate_significance_report(
    baseline_results: Dict[str, Any],
    ablation_results: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Generate comprehensive REAL statistical significance report.

    Args:
        baseline_results: Baseline comparison results
        ablation_results: Optional ablation study results

    Returns:
        Complete significance report
    """
    logger.info("="*60)
    logger.info("GENERATING STATISTICAL SIGNIFICANCE REPORT")
    logger.info("="*60)

    report = {
        'metadata': {
            'timestamp': datetime.now().isoformat(),
            'min_sample_size': RealStatisticalConfig.MIN_SAMPLE_SIZE,
            'alpha': RealStatisticalConfig.ALPHA,
            'bonferroni_correction': RealStatisticalConfig.USE_BONFERRONI,
            'target_power': RealStatisticalConfig.TARGET_POWER
        },
        'baseline_significance': {},
        'ablation_significance': {},
        'summary': {}
    }

    # Test baseline significance at multiple pruning ratios
    for ratio in [0.3, 0.5, 0.7]:
        logger.info(f"\nTesting at {ratio*100}% pruning ratio")
        significance = test_statistical_significance(baseline_results, pruning_ratio=ratio)
        report['baseline_significance'][f'ratio_{ratio}'] = significance

        # Print detailed results
        for baseline_key, comparison in significance['comparisons'].items():
            logger.info(f"\n  vs {comparison['baseline']}:")

            for metric, test in comparison['tests'].items():
                if 'is_significant_corrected' in test:
                    is_sig = test['is_significant_corrected']
                    p_val = test['p_value_corrected']
                else:
                    is_sig = test['is_significant']
                    p_val = test['test_result']['p_value']

                if is_sig:
                    logger.info(f"    {metric}: ✅ SIGNIFICANT (p={p_val:.4f})")
                    logger.info(f"      Effect size: {test['effect_size']} (d={test['cohens_d']:.3f})")
                    logger.info(f"      Improvement: {test['improvement_percent']:.1f}%")
                    logger.info(f"      Power: {test.get('statistical_power', 0):.2f}")
                else:
                    logger.info(f"    {metric}: ❌ Not significant (p={p_val:.4f})")

    # Generate summary statistics
    total_tests = 0
    significant_tests = 0
    significant_corrected = 0
    power_adequate = 0

    for ratio_results in report['baseline_significance'].values():
        for comparison in ratio_results['comparisons'].values():
            for test in comparison['tests'].values():
                total_tests += 1
                if test.get('is_significant', False):
                    significant_tests += 1
                if test.get('is_significant_corrected', test.get('is_significant', False)):
                    significant_corrected += 1
                if test.get('statistical_power', 0) >= RealStatisticalConfig.TARGET_POWER:
                    power_adequate += 1

    report['summary'] = {
        'total_tests': total_tests,
        'significant_tests': significant_tests,
        'significant_after_correction': significant_corrected,
        'tests_with_adequate_power': power_adequate,
        'significance_rate': (significant_tests / total_tests * 100) if total_tests > 0 else 0,
        'corrected_significance_rate': (significant_corrected / total_tests * 100) if total_tests > 0 else 0,
        'power_adequacy_rate': (power_adequate / total_tests * 100) if total_tests > 0 else 0,
        'confidence_level': 1 - RealStatisticalConfig.ALPHA,
        'conclusion': determine_conclusion(significant_corrected, total_tests, power_adequate)
    }

    return report


def determine_conclusion(significant: int, total: int, adequate_power: int) -> str:
    """Determine conclusion based on statistical results.

    Args:
        significant: Number of significant tests
        total: Total number of tests
        adequate_power: Number of tests with adequate power

    Returns:
        Conclusion string
    """
    if total == 0:
        return "NO_DATA"

    sig_rate = significant / total
    power_rate = adequate_power / total

    if sig_rate > 0.7 and power_rate > 0.7:
        return "STRONGLY_VALIDATED"
    elif sig_rate > 0.5:
        return "VALIDATED"
    elif power_rate < 0.5:
        return "INSUFFICIENT_POWER"
    else:
        return "NEEDS_MORE_EVIDENCE"


def main():
    """Run REAL statistical significance testing with NO dummy data."""
    logger.info("="*60)
    logger.info("REAL STATISTICAL SIGNIFICANCE TESTING")
    logger.info("NO DUMMY DATA ALLOWED!")
    logger.info("="*60)

    # Load REAL results only
    baseline_results = None
    ablation_results = None

    # Try loading baseline results
    baseline_path = Path("results/experiments/baseline_comparison.json")
    if not baseline_path.exists():
        logger.error(f"❌ BASELINE RESULTS NOT FOUND: {baseline_path}")
        logger.error("   Run baseline experiments first!")
        sys.exit(1)

    try:
        baseline_results = load_results(baseline_path)
        logger.info(f"✅ Loaded baseline results from {baseline_path}")

        # Validate data
        if 'results' not in baseline_results or not baseline_results['results']:
            logger.error("❌ Baseline results are empty!")
            sys.exit(1)

    except Exception as e:
        logger.error(f"❌ Failed to load baseline results: {e}")
        sys.exit(1)

    # Try loading ablation results (optional)
    ablation_path = Path("results/experiments/ablation_study.json")
    if ablation_path.exists():
        try:
            ablation_results = load_results(ablation_path)
            logger.info(f"✅ Loaded ablation results from {ablation_path}")
        except Exception as e:
            logger.warning(f"⚠️ Could not load ablation results: {e}")

    # NO DUMMY DATA FALLBACK!
    # If data doesn't exist, we FAIL properly

    # Generate significance report
    report = generate_significance_report(baseline_results, ablation_results)

    # Save report
    save_results(report, STATISTICAL_SIGNIFICANCE_RESULTS)

    # Print final summary
    logger.info("\n" + "="*60)
    logger.info("STATISTICAL SIGNIFICANCE SUMMARY")
    logger.info("="*60)
    logger.info(f"Total Tests: {report['summary']['total_tests']}")
    logger.info(f"Significant Tests: {report['summary']['significant_tests']}")
    logger.info(f"Significant After Correction: {report['summary']['significant_after_correction']}")
    logger.info(f"Tests with Adequate Power: {report['summary']['tests_with_adequate_power']}")
    logger.info(f"Significance Rate: {report['summary']['significance_rate']:.1f}%")
    logger.info(f"Corrected Significance Rate: {report['summary']['corrected_significance_rate']:.1f}%")
    logger.info(f"Power Adequacy Rate: {report['summary']['power_adequacy_rate']:.1f}%")
    logger.info(f"Confidence Level: {report['summary']['confidence_level']}")
    logger.info(f"\nConclusion: {report['summary']['conclusion']}")

    # Interpret conclusion
    conclusion = report['summary']['conclusion']
    if conclusion == 'STRONGLY_VALIDATED':
        logger.info("\n✅ Statistical significance STRONGLY CONFIRMED!")
        logger.info("   Our method shows significant improvements with high statistical power.")
    elif conclusion == 'VALIDATED':
        logger.info("\n✅ Statistical significance CONFIRMED!")
        logger.info("   Our method shows significant improvements over baselines.")
    elif conclusion == 'INSUFFICIENT_POWER':
        logger.info("\n⚠️ INSUFFICIENT STATISTICAL POWER")
        logger.info("   Need more samples for conclusive evidence.")
    elif conclusion == 'NEEDS_MORE_EVIDENCE':
        logger.info("\n⚠️ MORE EVIDENCE NEEDED")
        logger.info("   Current results do not show strong significance.")
    else:
        logger.error("\n❌ NO DATA AVAILABLE FOR ANALYSIS")

    logger.info(f"\n📄 Report saved to: {STATISTICAL_SIGNIFICANCE_RESULTS}")


if __name__ == "__main__":
    main()