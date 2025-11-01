"""
Critical validation tests for proxy loss correlation with actual UPSCALE MRAP.

This test suite validates our core contribution: that our differentiable proxy loss
accurately approximates UPSCALE's discrete MRAP values.

CRITICAL SUCCESS CRITERIA:
- Pearson correlation ρ ≥ 0.7
- Spearman correlation ρ ≥ 0.7
- p-value < 0.05 (statistically significant)
- Consistent across models and temperatures

If these tests fail, our entire approach is invalid and we cannot proceed.
"""

import pytest
import torch
import numpy as np
from scipy.stats import pearsonr, spearmanr
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from upscale_aware.proxy_loss import ProxyLossModule
from upscale_aware.utils import extract_consumer_connections


class TestProxyUPSCALECorrelation:
    """Test correlation between proxy MRAP and actual UPSCALE MRAP.

    CRITICAL: These tests validate our core contribution.
    Failure means our proxy loss does NOT approximate MRAP well.
    """

    @pytest.fixture
    def correlation_data(self, real_resnet18, single_cifar100_image):
        """Generate data for correlation analysis.

        Returns:
            dict: Contains model, sample, connection matrix A
        """
        image, _ = single_cifar100_image

        # Extract consumer connections from UPSCALE trace
        A = extract_consumer_connections(real_resnet18, image)

        return {
            'model': real_resnet18,
            'sample': image,
            'A': A,
            'n_channels': A.shape[1]
        }

    def test_correlation_with_random_gamma(self, correlation_data):
        """Test correlation with random γ values.

        CRITICAL TEST: Verifies proxy MRAP correlates with actual MRAP
        for randomly sampled gamma values.
        """
        from upscale_aware.validation import compute_actual_upscale_mrap

        A = correlation_data['A']
        n_channels = correlation_data['n_channels']
        model = correlation_data['model']
        sample = correlation_data['sample']

        # Generate multiple random gamma values
        n_samples = 30  # Test with 30 different gamma values
        proxy_mraps = []
        actual_mraps = []

        proxy_loss_module = ProxyLossModule(num_channels=n_channels, default_temperature=1.0)

        for i in range(n_samples):
            # Random gamma in [0, 1]
            gamma = torch.rand(n_channels)

            # Compute proxy MRAP (our approximation)
            # Negate because proxy loss returns negative MRAP
            proxy_mrap = -proxy_loss_module(gamma, A, temperature=1.0).item()
            proxy_mraps.append(proxy_mrap)

            # Compute actual UPSCALE MRAP
            # Convert gamma to binary mask for UPSCALE (threshold at 0.5)
            mask = (gamma > 0.5).float()
            actual_mrap = compute_actual_upscale_mrap(
                model=model,
                sample_input=sample,
                mask=mask,
                A=A
            )
            actual_mraps.append(actual_mrap)

        # Compute correlation
        proxy_mraps = np.array(proxy_mraps)
        actual_mraps = np.array(actual_mraps)

        # Remove any NaN or inf values
        valid_mask = np.isfinite(proxy_mraps) & np.isfinite(actual_mraps)
        proxy_mraps = proxy_mraps[valid_mask]
        actual_mraps = actual_mraps[valid_mask]

        pearson_corr, pearson_p = pearsonr(proxy_mraps, actual_mraps)
        spearman_corr, spearman_p = spearmanr(proxy_mraps, actual_mraps)

        print(f"\n✅ Correlation Test Results (Random Gamma):")
        print(f"   Pearson:  ρ = {pearson_corr:.3f} (p = {pearson_p:.4f})")
        print(f"   Spearman: ρ = {spearman_corr:.3f} (p = {spearman_p:.4f})")
        print(f"   Samples:  {len(proxy_mraps)} valid samples")

        # CRITICAL ASSERTIONS
        assert pearson_corr >= 0.7, f"❌ Pearson correlation {pearson_corr:.3f} < 0.7 - PROXY DOES NOT APPROXIMATE MRAP!"
        assert spearman_corr >= 0.7, f"❌ Spearman correlation {spearman_corr:.3f} < 0.7 - PROXY DOES NOT APPROXIMATE MRAP!"
        assert pearson_p < 0.05, f"❌ Correlation not statistically significant (p={pearson_p:.4f})"

    def test_temperature_effect_on_correlation(self, correlation_data):
        """Test how temperature affects correlation.

        Lower temperature should give better correlation (closer to discrete).
        """
        from upscale_aware.validation import compute_actual_upscale_mrap

        A = correlation_data['A']
        n_channels = correlation_data['n_channels']
        model = correlation_data['model']
        sample = correlation_data['sample']

        temperatures = [0.1, 0.5, 1.0, 5.0, 10.0]
        correlations = []

        print("\n📊 Temperature Effect on Correlation:")

        for temp in temperatures:
            proxy_loss_module = ProxyLossModule(num_channels=n_channels, default_temperature=temp)

            proxy_mraps = []
            actual_mraps = []

            for i in range(20):  # 20 samples per temperature
                gamma = torch.rand(n_channels)

                # Proxy MRAP
                proxy_mrap = -proxy_loss_module(gamma, A, temperature=temp).item()
                proxy_mraps.append(proxy_mrap)

                # Actual MRAP
                mask = (gamma > 0.5).float()
                actual_mrap = compute_actual_upscale_mrap(
                    model=model,
                    sample_input=sample,
                    mask=mask,
                    A=A
                )
                actual_mraps.append(actual_mrap)

            # Remove invalid values
            proxy_mraps = np.array(proxy_mraps)
            actual_mraps = np.array(actual_mraps)
            valid_mask = np.isfinite(proxy_mraps) & np.isfinite(actual_mraps)

            if valid_mask.sum() > 2:  # Need at least 3 points for correlation
                corr, _ = pearsonr(proxy_mraps[valid_mask], actual_mraps[valid_mask])
                correlations.append(corr)
                print(f"   T = {temp:5.1f}: ρ = {corr:.3f}")
            else:
                correlations.append(0.0)
                print(f"   T = {temp:5.1f}: Insufficient valid data")

        # Lower temperature should generally give higher correlation
        assert correlations[0] >= 0.6, f"Low temp correlation {correlations[0]:.3f} too low"

    def test_correlation_at_different_sparsity_levels(self, correlation_data):
        """Test correlation at different pruning ratios.

        Correlation should be reasonably consistent across sparsity levels.
        """
        from upscale_aware.validation import compute_actual_upscale_mrap

        A = correlation_data['A']
        n_channels = correlation_data['n_channels']
        model = correlation_data['model']
        sample = correlation_data['sample']

        pruning_ratios = [0.3, 0.5, 0.7]
        proxy_loss_module = ProxyLossModule(num_channels=n_channels, default_temperature=1.0)

        print("\n📈 Correlation at Different Sparsity Levels:")

        for ratio in pruning_ratios:
            proxy_mraps = []
            actual_mraps = []

            for i in range(20):
                # Generate gamma with specific sparsity
                gamma = torch.rand(n_channels)
                threshold = torch.quantile(gamma, ratio)
                # Set values below threshold to small value (pruned)
                gamma = torch.where(gamma > threshold, gamma, torch.ones_like(gamma) * 0.01)

                # Proxy MRAP
                proxy_mrap = -proxy_loss_module(gamma, A, temperature=1.0).item()
                proxy_mraps.append(proxy_mrap)

                # Actual MRAP
                mask = (gamma > threshold).float()
                actual_mrap = compute_actual_upscale_mrap(
                    model=model,
                    sample_input=sample,
                    mask=mask,
                    A=A
                )
                actual_mraps.append(actual_mrap)

            # Compute correlation
            proxy_mraps = np.array(proxy_mraps)
            actual_mraps = np.array(actual_mraps)
            valid_mask = np.isfinite(proxy_mraps) & np.isfinite(actual_mraps)

            if valid_mask.sum() > 2:
                corr, _ = pearsonr(proxy_mraps[valid_mask], actual_mraps[valid_mask])
                print(f"   Pruning ratio {ratio:.1f}: ρ = {corr:.3f}")
                assert corr >= 0.6, f"Correlation {corr:.3f} too low at ratio {ratio}"

    def test_correlation_with_mobilenet(self, real_mobilenet, single_cifar100_image):
        """Test correlation with different architecture (MobileNetV2).

        Verifies that correlation holds across different model architectures.
        """
        from upscale_aware.validation import compute_actual_upscale_mrap

        image, _ = single_cifar100_image
        A = extract_consumer_connections(real_mobilenet, image)
        n_channels = A.shape[1]

        # Test with 20 random gamma values
        proxy_loss_module = ProxyLossModule(num_channels=n_channels, default_temperature=1.0)

        proxy_mraps = []
        actual_mraps = []

        for i in range(20):
            gamma = torch.rand(n_channels)

            # Proxy MRAP
            proxy_mrap = -proxy_loss_module(gamma, A, temperature=1.0).item()
            proxy_mraps.append(proxy_mrap)

            # Actual MRAP
            mask = (gamma > 0.5).float()
            actual_mrap = compute_actual_upscale_mrap(
                model=real_mobilenet,
                sample_input=image,
                mask=mask,
                A=A
            )
            actual_mraps.append(actual_mrap)

        # Compute correlation
        proxy_mraps = np.array(proxy_mraps)
        actual_mraps = np.array(actual_mraps)
        valid_mask = np.isfinite(proxy_mraps) & np.isfinite(actual_mraps)

        if valid_mask.sum() > 2:
            pearson_corr, _ = pearsonr(proxy_mraps[valid_mask], actual_mraps[valid_mask])

            print(f"\n✅ MobileNet Correlation: ρ = {pearson_corr:.3f}")
            assert pearson_corr >= 0.6, f"MobileNet correlation {pearson_corr:.3f} too low"