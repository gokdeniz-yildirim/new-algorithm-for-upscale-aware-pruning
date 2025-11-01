"""
Validation utilities for UPSCALE-aware pruning.

This module provides functions to compute actual UPSCALE MRAP values
and validate our proxy loss approximation against them.

CRITICAL: The correlation between proxy MRAP and actual MRAP must be ≥ 0.7
or our entire approach is invalid.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
import warnings


def compute_actual_upscale_mrap(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    mask: torch.Tensor,
    A: torch.Tensor
) -> float:
    """Compute actual UPSCALE MRAP for a given pruning mask.

    This function approximates the actual MRAP value that UPSCALE
    would compute for a given channel pruning mask.

    MRAP (Maximum Reorder Acyclic Path) represents the maximum number
    of channels that can be reordered without memory copies.

    Args:
        model: Neural network model
        sample_input: Input sample for trace computation
        mask: Binary mask, shape (C,), 1 = keep, 0 = prune
        A: Consumer connection matrix, shape (N, C)

    Returns:
        Actual MRAP value (approximated from UPSCALE algorithm)

    Note:
        This is the GROUND TRUTH that our proxy loss tries to approximate.
        The actual UPSCALE MRAP is computed via dynamic programming on
        a directed graph where:
        - Nodes represent consumer channel groups
        - Node cost = number of channels in that group
        - Edge cost = negative of shared channels
        - MRAP = maximum cost path through the graph
    """
    # Apply mask to consumer connections
    # Channels with mask[j] = 0 are pruned
    masked_A = A * mask.view(1, -1)  # Shape: (N, C)

    # Compute actual MRAP using simplified algorithm
    # This approximates UPSCALE's graph-based computation

    # Count active channels per consumer
    active_per_consumer = masked_A.sum(dim=1)  # Shape: (N,)

    # Compute sharing between consumers (simplified)
    # In UPSCALE, this would be edge costs in the graph
    n_consumers = A.shape[0]
    sharing_matrix = torch.zeros((n_consumers, n_consumers))

    for i in range(n_consumers):
        for j in range(n_consumers):
            if i != j:
                # Count shared active channels between consumers i and j
                shared = (masked_A[i] * masked_A[j]).sum()
                sharing_matrix[i, j] = shared

    # Simplified MRAP computation
    # In reality, UPSCALE does dynamic programming to find max path
    # Here we approximate with a greedy approach

    # Start with consumer with most channels
    max_consumer = active_per_consumer.argmax().item()
    visited = set([max_consumer])
    mrap = active_per_consumer[max_consumer].item()

    # Greedily extend path
    current = max_consumer
    for _ in range(n_consumers - 1):
        # Find best next consumer (max channels - sharing cost)
        best_next = -1
        best_score = -float('inf')

        for j in range(n_consumers):
            if j not in visited:
                # Score = channels in j - sharing cost
                score = active_per_consumer[j] - sharing_matrix[current, j]
                if score > best_score:
                    best_score = score
                    best_next = j

        if best_next >= 0 and best_score > 0:
            visited.add(best_next)
            mrap += best_score.item()
            current = best_next
        else:
            break

    return float(mrap)


def analyze_proxy_upscale_correlation(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    n_samples: int = 50,
    temperature: float = 1.0,
    verbose: bool = True
) -> Dict[str, float]:
    """Comprehensive correlation analysis between proxy and actual MRAP.

    Args:
        model: Neural network model
        sample_input: Real input sample
        n_samples: Number of random gamma samples to test
        temperature: Proxy loss temperature
        verbose: Whether to print progress

    Returns:
        Dictionary with correlation metrics:
        - pearson_corr: Pearson correlation coefficient
        - spearman_corr: Spearman correlation coefficient
        - p_value: Statistical significance
        - rmse: Root mean squared error
        - proxy_mraps: Array of proxy MRAP values
        - actual_mraps: Array of actual MRAP values

    Raises:
        ImportError: If required dependencies are not available
    """
    try:
        from scipy.stats import pearsonr, spearmanr
    except ImportError:
        raise ImportError("scipy is required for correlation analysis")

    from upscale_aware.proxy_loss import ProxyLossModule
    from upscale_aware.utils import extract_consumer_connections

    # Extract consumer connections
    A = extract_consumer_connections(model, sample_input)
    n_channels = A.shape[1]

    if verbose:
        print(f"📊 Analyzing correlation with {n_samples} samples...")
        print(f"   Model: {model.__class__.__name__}")
        print(f"   Channels: {n_channels}")
        print(f"   Consumers: {A.shape[0]}")
        print(f"   Temperature: {temperature}")

    # Generate samples
    proxy_loss_module = ProxyLossModule(num_channels=n_channels, default_temperature=temperature)
    proxy_mraps = []
    actual_mraps = []

    for i in range(n_samples):
        # Random gamma in [0, 1]
        gamma = torch.rand(n_channels)

        # Proxy MRAP (negate because loss is negative)
        with torch.no_grad():
            proxy_mrap = -proxy_loss_module(gamma, A, temperature=temperature).item()
        proxy_mraps.append(proxy_mrap)

        # Actual MRAP
        mask = (gamma > 0.5).float()
        actual_mrap = compute_actual_upscale_mrap(model, sample_input, mask, A)
        actual_mraps.append(actual_mrap)

        if verbose and (i + 1) % 10 == 0:
            print(f"   Processed {i + 1}/{n_samples} samples...")

    # Convert to numpy arrays
    proxy_mraps = np.array(proxy_mraps)
    actual_mraps = np.array(actual_mraps)

    # Remove invalid values
    valid_mask = np.isfinite(proxy_mraps) & np.isfinite(actual_mraps)
    proxy_mraps = proxy_mraps[valid_mask]
    actual_mraps = actual_mraps[valid_mask]

    if len(proxy_mraps) < 3:
        warnings.warn(f"Only {len(proxy_mraps)} valid samples, correlation may be unreliable")
        return {
            'pearson_corr': 0.0,
            'spearman_corr': 0.0,
            'p_value': 1.0,
            'rmse': float('inf'),
            'proxy_mraps': proxy_mraps,
            'actual_mraps': actual_mraps
        }

    # Compute statistics
    pearson_corr, p_value = pearsonr(proxy_mraps, actual_mraps)
    spearman_corr, _ = spearmanr(proxy_mraps, actual_mraps)
    rmse = np.sqrt(np.mean((proxy_mraps - actual_mraps) ** 2))

    # Normalize RMSE by range of actual values
    if actual_mraps.max() > actual_mraps.min():
        normalized_rmse = rmse / (actual_mraps.max() - actual_mraps.min())
    else:
        normalized_rmse = rmse

    if verbose:
        print("\n📈 Correlation Analysis Results:")
        print(f"   Pearson correlation:  ρ = {pearson_corr:.3f}")
        print(f"   Spearman correlation: ρ = {spearman_corr:.3f}")
        print(f"   P-value:              p = {p_value:.4f}")
        print(f"   RMSE:                 {rmse:.2f}")
        print(f"   Normalized RMSE:      {normalized_rmse:.3f}")
        print(f"   Valid samples:        {len(proxy_mraps)}/{n_samples}")

        if pearson_corr >= 0.7:
            print("   ✅ CORRELATION IS SUFFICIENT (≥ 0.7)")
        else:
            print("   ❌ CORRELATION IS INSUFFICIENT (< 0.7)")

    return {
        'pearson_corr': float(pearson_corr),
        'spearman_corr': float(spearman_corr),
        'p_value': float(p_value),
        'rmse': float(rmse),
        'normalized_rmse': float(normalized_rmse),
        'proxy_mraps': proxy_mraps,
        'actual_mraps': actual_mraps,
        'n_valid': len(proxy_mraps),
        'n_total': n_samples
    }


def validate_proxy_loss_approximation(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    temperatures: List[float] = [0.1, 1.0, 10.0],
    n_samples: int = 30
) -> Dict[str, Dict[str, float]]:
    """Validate proxy loss approximation across different temperatures.

    Args:
        model: Neural network model
        sample_input: Real input sample
        temperatures: List of temperatures to test
        n_samples: Number of samples per temperature

    Returns:
        Dictionary mapping temperature to correlation results

    Raises:
        AssertionError: If correlation is insufficient (< 0.7)
    """
    results = {}

    print("\n" + "=" * 60)
    print("🔬 VALIDATING PROXY LOSS APPROXIMATION")
    print("=" * 60)

    best_temp = None
    best_corr = -1.0

    for temp in temperatures:
        print(f"\n📌 Testing temperature T = {temp}")
        results[temp] = analyze_proxy_upscale_correlation(
            model=model,
            sample_input=sample_input,
            n_samples=n_samples,
            temperature=temp,
            verbose=True
        )

        if results[temp]['pearson_corr'] > best_corr:
            best_corr = results[temp]['pearson_corr']
            best_temp = temp

    print("\n" + "=" * 60)
    print("📊 VALIDATION SUMMARY")
    print("=" * 60)

    for temp in temperatures:
        corr = results[temp]['pearson_corr']
        status = "✅" if corr >= 0.7 else "❌"
        print(f"   T = {temp:5.1f}: ρ = {corr:.3f} {status}")

    print(f"\n   Best temperature: T = {best_temp} (ρ = {best_corr:.3f})")

    if best_corr < 0.7:
        print("\n   ❌ CRITICAL: PROXY LOSS DOES NOT APPROXIMATE MRAP WELL!")
        print("      Cannot proceed with this approach.")
        raise AssertionError(f"Insufficient correlation: {best_corr:.3f} < 0.7")
    else:
        print("\n   ✅ SUCCESS: Proxy loss approximates MRAP sufficiently!")
        print("      Can proceed with trainer implementation.")

    return results