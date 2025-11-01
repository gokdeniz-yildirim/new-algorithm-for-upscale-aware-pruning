#!/usr/bin/env python3
"""
Comprehensive tests for the saliency variance formula fix.
This ensures the fixed formula correctly measures sharing quality.
"""

import pytest
import torch
import numpy as np
import sys
sys.path.insert(0, 'src')

from upscale_aware.saliency import compute_sharing_quality


class TestSharingQualityFix:
    """Test suite for the fixed sharing quality formula."""

    def test_uniform_patterns_max_quality(self):
        """Test that uniform patterns get maximum quality score."""
        # All consumers use channel
        A_all_use = torch.ones(10, 1)
        quality = compute_sharing_quality(A_all_use)
        assert torch.allclose(quality, torch.tensor([1.0])), \
            f"All-use pattern should have quality=1.0, got {quality.item()}"

        # No consumers use channel
        A_none_use = torch.zeros(10, 1)
        quality = compute_sharing_quality(A_none_use)
        assert torch.allclose(quality, torch.tensor([1.0])), \
            f"None-use pattern should have quality=1.0, got {quality.item()}"

    def test_half_pattern_min_quality(self):
        """Test that half/half pattern gets minimum quality score."""
        # Half consumers use channel (maximum variance)
        A_half = torch.tensor([[1.], [1.], [1.], [1.], [1.],
                              [0.], [0.], [0.], [0.], [0.]])
        quality = compute_sharing_quality(A_half)

        # For p=0.5, variance=0.25, quality should be 0
        # Allow small tolerance for floating point
        assert quality.item() < 0.1, \
            f"Half pattern should have quality≈0, got {quality.item()}"

    def test_variance_ordering(self):
        """Test that quality correctly orders different sharing patterns."""
        # Create patterns with different variance levels
        patterns = {
            "uniform_all": torch.ones(8, 1),      # var=0, quality=1
            "uniform_none": torch.zeros(8, 1),    # var=0, quality=1
            "one_user": torch.tensor([[1.]] + [[0.]] * 7),  # low var, high quality
            "two_users": torch.tensor([[1.]] * 2 + [[0.]] * 6),  # medium var
            "three_users": torch.tensor([[1.]] * 3 + [[0.]] * 5),  # higher var
            "half_users": torch.tensor([[1.]] * 4 + [[0.]] * 4),  # max var, min quality
        }

        qualities = {}
        for name, pattern in patterns.items():
            quality = compute_sharing_quality(pattern)
            qualities[name] = quality.item()

        # Check ordering
        assert qualities["uniform_all"] == pytest.approx(1.0, abs=1e-5)
        assert qualities["uniform_none"] == pytest.approx(1.0, abs=1e-5)
        assert qualities["one_user"] > qualities["two_users"]
        assert qualities["two_users"] > qualities["three_users"]
        assert qualities["three_users"] > qualities["half_users"]
        assert qualities["half_users"] == pytest.approx(0.0, abs=0.1)

        print("Quality ordering (should decrease):")
        for name in ["uniform_all", "one_user", "two_users", "three_users", "half_users"]:
            print(f"  {name}: {qualities[name]:.4f}")

    def test_multi_channel(self):
        """Test quality computation for multiple channels."""
        # Create matrix with different patterns per channel
        A = torch.tensor([
            [1, 1, 0],  # Channel 0: used by 3
            [1, 0, 1],  # Channel 1: used by 1
            [1, 0, 0],  # Channel 2: used by 2
            [0, 0, 1],
        ], dtype=torch.float)

        qualities = compute_sharing_quality(A)

        # Channel 0: 3/4 usage, moderate variance
        # Channel 1: 1/4 usage, lower variance
        # Channel 2: 2/4 usage, maximum variance

        assert qualities.shape == torch.Size([3])
        assert (qualities >= 0).all() and (qualities <= 1).all()

        # Channel with p=0.5 should have lowest quality
        assert qualities[2] < qualities[0]
        assert qualities[2] < qualities[1]

    def test_quality_range(self):
        """Test that quality scores are always in [0, 1] range."""
        # Generate random binary matrices
        for _ in range(10):
            N = np.random.randint(5, 20)
            C = np.random.randint(3, 10)
            A = torch.bernoulli(torch.rand(N, C))

            qualities = compute_sharing_quality(A)

            assert (qualities >= 0).all(), "Quality scores must be >= 0"
            assert (qualities <= 1).all(), "Quality scores must be <= 1"

    def test_gradient_flow(self):
        """Test that gradients flow correctly through the fixed formula."""
        # Create a matrix with gradient tracking
        A = torch.rand(10, 5, requires_grad=True)

        # Compute quality
        qualities = compute_sharing_quality(A)

        # Create a loss
        loss = qualities.sum()

        # Check gradient computation
        loss.backward()

        assert A.grad is not None, "Gradients should flow through quality computation"
        assert not torch.isnan(A.grad).any(), "Gradients should not contain NaN"
        assert torch.isfinite(A.grad).all(), "Gradients should be finite"

    def test_formula_correctness(self):
        """Test the exact formula Q = 1 - 4*variance."""
        # Create known patterns
        test_cases = [
            (torch.ones(10, 1), 0.0, 1.0),    # var=0, Q=1
            (torch.zeros(10, 1), 0.0, 1.0),   # var=0, Q=1
            (torch.tensor([[1.]] * 5 + [[0.]] * 5), 0.25, 0.0),  # var=0.25, Q=0
            (torch.tensor([[1.]] * 3 + [[0.]] * 7), 3*7/100, 1-4*3*7/100),  # p=0.3, var=0.3*0.7=0.21
        ]

        for pattern, expected_var, expected_quality in test_cases:
            actual_var = pattern.var(dim=0, unbiased=False).item()  # Use population variance
            actual_quality = compute_sharing_quality(pattern).item()

            assert actual_var == pytest.approx(expected_var, abs=0.01), \
                f"Variance mismatch: expected {expected_var}, got {actual_var}"

            # Verify formula: Q = 1 - 4*var
            formula_quality = max(0, 1 - 4 * actual_var)
            assert actual_quality == pytest.approx(formula_quality, abs=1e-5), \
                f"Formula mismatch: computed {actual_quality}, formula gives {formula_quality}"

    def test_edge_cases(self):
        """Test edge cases and boundary conditions."""
        # Single consumer
        A_single = torch.tensor([[1, 0, 1]], dtype=torch.float)
        quality = compute_sharing_quality(A_single)
        assert quality.shape == torch.Size([3])
        assert (quality == 1.0).all(), "Single consumer should have perfect quality"

        # Single channel
        A_single_ch = torch.rand(20, 1) > 0.5
        A_single_ch = A_single_ch.float()
        quality = compute_sharing_quality(A_single_ch)
        assert quality.shape == torch.Size([1])
        assert 0 <= quality.item() <= 1

        # Empty matrix (if supported)
        try:
            A_empty = torch.zeros(0, 5)
            quality = compute_sharing_quality(A_empty)
            # If it doesn't error, check output
            assert quality.shape == torch.Size([5])
        except:
            # Empty matrix might not be supported, that's ok
            pass

    def test_real_world_scenario(self):
        """Test with a realistic consumer-channel pattern."""
        # Simulate ResNet-like architecture
        # Early layers: many consumers (dense connections)
        # Late layers: few consumers (sparse connections)

        # 10 consumers, 64 channels (like conv1 in ResNet)
        A = torch.zeros(10, 64)

        # Channels 0-15: used by most consumers (important early features)
        A[:8, :16] = 1

        # Channels 16-31: used by half consumers (moderate importance)
        A[::2, 16:32] = 1

        # Channels 32-47: used by few consumers (specialized features)
        A[:2, 32:48] = 1

        # Channels 48-63: random usage (noise/redundant features)
        A[:, 48:] = torch.bernoulli(torch.ones(10, 16) * 0.3)

        qualities = compute_sharing_quality(A)

        # Check that heavily shared channels have high quality
        # Channels 0-15 are used by 8/10 consumers, variance = 0.8*0.2 = 0.16
        # Quality = 1 - 4*0.16 = 0.36
        assert qualities[:16].mean() > 0.3, "Heavily shared channels should have reasonable quality"

        # Check that randomly used channels have lower quality
        assert qualities[48:].mean() < qualities[:16].mean(), \
            "Random channels should have lower quality than uniform ones"

    def test_invariance_properties(self):
        """Test mathematical invariance properties."""
        # Consumer permutation invariance
        A = torch.rand(10, 5) > 0.5
        A = A.float()
        quality1 = compute_sharing_quality(A)

        perm = torch.randperm(10)
        A_perm = A[perm]
        quality2 = compute_sharing_quality(A_perm)

        assert torch.allclose(quality1, quality2), \
            "Quality should be invariant to consumer permutation"

        # Channel independence
        A_combined = torch.cat([A, A], dim=1)
        quality_combined = compute_sharing_quality(A_combined)

        assert torch.allclose(quality_combined[:5], quality1), \
            "Channels should be evaluated independently"
        assert torch.allclose(quality_combined[5:], quality1), \
            "Duplicated channels should have same quality"


@pytest.fixture
def device():
    """Fixture to get available device (CPU or CUDA)."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def test_device_compatibility(device):
    """Test that the fix works on both CPU and GPU."""
    # Create test data on device
    A = torch.rand(10, 5, device=device) > 0.5
    A = A.float()

    # Compute quality
    quality = compute_sharing_quality(A)

    # Check that result is on same device
    assert quality.device == A.device

    # Check that values are valid
    assert (quality >= 0).all()
    assert (quality <= 1).all()


if __name__ == "__main__":
    # Run tests
    test_suite = TestSharingQualityFix()

    print("Running comprehensive tests for variance fix...")
    print("=" * 60)

    # Run each test
    tests = [
        ("Uniform patterns", test_suite.test_uniform_patterns_max_quality),
        ("Half pattern", test_suite.test_half_pattern_min_quality),
        ("Variance ordering", test_suite.test_variance_ordering),
        ("Multi-channel", test_suite.test_multi_channel),
        ("Quality range", test_suite.test_quality_range),
        ("Gradient flow", test_suite.test_gradient_flow),
        ("Formula correctness", test_suite.test_formula_correctness),
        ("Edge cases", test_suite.test_edge_cases),
        ("Real world", test_suite.test_real_world_scenario),
        ("Invariance", test_suite.test_invariance_properties),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        try:
            test_func()
            print(f"✅ {name} test passed")
            passed += 1
        except AssertionError as e:
            print(f"❌ {name} test failed: {e}")
            failed += 1
        except Exception as e:
            print(f"❌ {name} test error: {e}")
            failed += 1

    # Test device compatibility separately
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    try:
        test_device_compatibility(device)
        print(f"✅ Device compatibility test passed ({device})")
        passed += 1
    except Exception as e:
        print(f"❌ Device compatibility test failed: {e}")
        failed += 1

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")

    if failed == 0:
        print("\n✅ ALL TESTS PASSED! Variance fix is working correctly.")
    else:
        print(f"\n❌ {failed} tests failed. Please review the implementation.")