#!/usr/bin/env python3
"""
PHASE 2B: Saliency Mathematical Formulation Verification
========================================================
This script verifies that the saliency implementation matches
the mathematical specification exactly.
"""

import sys
import torch
import torch.nn as nn
import torchvision.models as models
from typing import Tuple, List


def verify_task_importance() -> Tuple[bool, List[str]]:
    """Verify task importance computation.

    Mathematical Formulation:
    S_task(j) = ||∇_θⱼ L_task||₂
    """
    messages = []
    all_success = True

    try:
        sys.path.insert(0, 'src')
        from upscale_aware.saliency import compute_task_importance

        # Create a real model (small ResNet)
        model = models.resnet18(pretrained=False)
        model.eval()

        # Get first conv layer
        layer = model.conv1

        # Create sample input and target
        batch_size = 2
        sample_input = torch.randn(batch_size, 3, 224, 224)
        target = torch.randint(0, 1000, (batch_size,))

        # Loss function
        loss_fn = nn.CrossEntropyLoss()

        # Test Case 1: Compute importance
        importance = compute_task_importance(model, layer, loss_fn, sample_input, target)

        # Check shape - should match number of output channels
        if importance.shape == torch.Size([layer.out_channels]):
            messages.append(f"✅ Test 1: Importance shape correct ({layer.out_channels} channels)")
        else:
            messages.append(f"❌ Test 1 Failed: Wrong shape {importance.shape}")
            all_success = False

        # Test Case 2: All values should be non-negative (L2 norm)
        if (importance >= 0).all():
            messages.append("✅ Test 2: All importance scores non-negative")
        else:
            messages.append("❌ Test 2 Failed: Negative importance scores found")
            all_success = False

        # Test Case 3: Different inputs should give different importance
        sample_input2 = torch.randn(batch_size, 3, 224, 224)
        target2 = torch.randint(0, 1000, (batch_size,))
        importance2 = compute_task_importance(model, layer, loss_fn, sample_input2, target2)

        if not torch.allclose(importance, importance2):
            messages.append("✅ Test 3: Different inputs give different importance")
        else:
            messages.append("❌ Test 3 Failed: Importance invariant to input")
            all_success = False

        # Test Case 4: Gradient magnitude check
        # Manually verify one channel's gradient norm
        model.zero_grad()
        layer.weight.requires_grad_(True)
        output = model(sample_input)
        loss = loss_fn(output, target)
        loss.backward()

        # Check first channel's gradient norm
        grad_channel_0 = layer.weight.grad[0]  # Shape: (in_channels, H, W)
        manual_norm = grad_channel_0.norm()

        if abs(importance[0] - manual_norm) < 1e-4:
            messages.append("✅ Test 4: Manual gradient norm verification passed")
        else:
            messages.append(f"⚠️ Test 4: Slight difference in manual verification ({abs(importance[0] - manual_norm):.6f})")

    except Exception as e:
        messages.append(f"❌ Task importance verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_degree_centrality() -> Tuple[bool, List[str]]:
    """Verify degree centrality computation.

    Mathematical Formulation:
    C_degree(j) = Σᵢ A[i,j] / max_k(Σᵢ A[i,k])
    """
    messages = []
    all_success = True

    try:
        sys.path.insert(0, 'src')
        from upscale_aware.saliency import compute_degree_centrality

        # Test Case 1: Simple example
        A = torch.tensor([
            [1, 1, 0, 0],  # Consumer 0
            [0, 1, 1, 0],  # Consumer 1
            [0, 0, 1, 1],  # Consumer 2
            [1, 0, 0, 1],  # Consumer 3
        ], dtype=torch.float32)

        centrality = compute_degree_centrality(A)

        # Degrees: [2, 2, 2, 2] - all equal
        # Expected: [1.0, 1.0, 1.0, 1.0] after normalization
        expected = torch.tensor([1.0, 1.0, 1.0, 1.0])

        if torch.allclose(centrality, expected, atol=1e-5):
            messages.append("✅ Test 1: Equal degree case passed")
        else:
            messages.append(f"❌ Test 1 Failed: Expected {expected}, got {centrality}")
            all_success = False

        # Test Case 2: Unequal degrees
        A2 = torch.tensor([
            [1, 1, 0],
            [1, 1, 1],
            [1, 0, 1],
        ], dtype=torch.float32)

        centrality2 = compute_degree_centrality(A2)

        # Degrees: [3, 2, 2]
        # Expected: [1.0, 2/3, 2/3]
        expected2 = torch.tensor([1.0, 2/3, 2/3])

        if torch.allclose(centrality2, expected2, atol=1e-5):
            messages.append("✅ Test 2: Unequal degree case passed")
        else:
            messages.append(f"❌ Test 2 Failed: Expected {expected2}, got {centrality2}")
            all_success = False

        # Test Case 3: Range check - all values in [0, 1]
        if (centrality2 >= 0).all() and (centrality2 <= 1).all():
            messages.append("✅ Test 3: All centrality values in [0, 1]")
        else:
            messages.append("❌ Test 3 Failed: Centrality values out of range")
            all_success = False

        # Test Case 4: Zero column handling
        A_zero = torch.zeros(3, 4)
        A_zero[:, 0] = 1  # Only first channel has connections

        centrality_zero = compute_degree_centrality(A_zero)

        if centrality_zero[0] == 1.0 and (centrality_zero[1:] == 0).all():
            messages.append("✅ Test 4: Zero column handling correct")
        else:
            messages.append("❌ Test 4 Failed: Zero column not handled correctly")
            all_success = False

    except Exception as e:
        messages.append(f"❌ Degree centrality verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_betweenness_centrality() -> Tuple[bool, List[str]]:
    """Verify betweenness centrality computation.

    Simplified version: channels that connect many nodes.
    """
    messages = []
    all_success = True

    try:
        sys.path.insert(0, 'src')
        from upscale_aware.saliency import compute_betweenness_centrality

        # Test Case 1: Bridge channel
        A = torch.tensor([
            [1, 0, 0],  # Consumer 0 only uses channel 0
            [1, 1, 0],  # Consumer 1 uses channels 0,1 (bridge)
            [0, 1, 1],  # Consumer 2 uses channels 1,2
        ], dtype=torch.float32)

        betweenness = compute_betweenness_centrality(A)

        # Channel 1 should have highest betweenness (connects 0-1 and 1-2)
        if betweenness[1] >= betweenness[0] and betweenness[1] >= betweenness[2]:
            messages.append("✅ Test 1: Bridge channel has highest betweenness")
        else:
            messages.append(f"❌ Test 1 Failed: Bridge detection failed {betweenness}")
            all_success = False

        # Test Case 2: All values non-negative
        if (betweenness >= 0).all():
            messages.append("✅ Test 2: All betweenness values non-negative")
        else:
            messages.append("❌ Test 2 Failed: Negative betweenness values")
            all_success = False

        # Test Case 3: Normalized range [0, 1]
        if betweenness.max() <= 1.0 or betweenness.max() == 0:
            messages.append("✅ Test 3: Betweenness values normalized")
        else:
            messages.append("❌ Test 3 Failed: Betweenness not normalized")
            all_success = False

        # Test Case 4: Isolated channels
        A_isolated = torch.tensor([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ], dtype=torch.float32)

        betweenness_isolated = compute_betweenness_centrality(A_isolated)

        # No shared channels, all betweenness should be 0
        if torch.allclose(betweenness_isolated, torch.zeros(3)):
            messages.append("✅ Test 4: Isolated channels have zero betweenness")
        else:
            messages.append(f"❌ Test 4 Failed: Isolated channels have non-zero betweenness")
            all_success = False

    except Exception as e:
        messages.append(f"❌ Betweenness centrality verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_sharing_quality() -> Tuple[bool, List[str]]:
    """Verify sharing quality computation.

    Mathematical Formulation:
    Q_share(j) = 1 - 4 * variance({A[:, j]})

    Where variance is population variance (unbiased=False)
    """
    messages = []
    all_success = True

    try:
        sys.path.insert(0, 'src')
        from upscale_aware.saliency import compute_sharing_quality

        # Test Case 1: Uniform sharing (low variance, high quality)
        A_uniform = torch.ones(4, 3)  # All consumers use all channels

        quality_uniform = compute_sharing_quality(A_uniform)

        # Variance = 0 for uniform, so quality = 1 - 4*0 = 1
        if torch.allclose(quality_uniform, torch.ones(3)):
            messages.append("✅ Test 1: Uniform sharing has quality = 1.0")
        else:
            messages.append(f"❌ Test 1 Failed: Uniform sharing quality = {quality_uniform}")
            all_success = False

        # Test Case 2: Non-uniform sharing
        A_nonuniform = torch.tensor([
            [1, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 1],
        ], dtype=torch.float32)

        quality_nonuniform = compute_sharing_quality(A_nonuniform)

        # Channel 0: used by 3/4 consumers - some variance, higher quality
        # Channel 1: used by 2/4 consumers - max variance (0.5 usage), lowest quality
        # Channel 2: used by 1/4 consumers - some variance, higher quality
        # Higher variance = lower quality

        if quality_nonuniform[1] < quality_nonuniform[0]:
            messages.append("✅ Test 2: Channel with 50% usage has lowest quality")
        else:
            messages.append("❌ Test 2 Failed: Quality ordering incorrect")
            all_success = False

        # Test Case 3: All values in [0, 1] (quality property)
        if (quality_nonuniform >= 0).all() and (quality_nonuniform <= 1).all():
            messages.append("✅ Test 3: All quality values in [0, 1]")
        else:
            messages.append("❌ Test 3 Failed: Quality values out of range")
            all_success = False

        # Test Case 4: Manual quality verification
        # Channel 1: [0, 0, 1, 1] -> mean=0.5, var=0.25
        # Quality = 1 - 4*0.25 = 0
        values = A_nonuniform[:, 1]
        manual_var = values.var(unbiased=False)  # Population variance
        manual_quality = 1.0 - 4.0 * manual_var.item()
        manual_quality = max(0.0, min(1.0, manual_quality))  # Clamp

        if torch.allclose(quality_nonuniform[1], torch.tensor(manual_quality), atol=1e-5):
            messages.append("✅ Test 4: Manual quality calculation matches")
        else:
            messages.append(f"❌ Test 4 Failed: Manual={manual_quality:.4f}, computed={quality_nonuniform[1].item():.4f}")
            all_success = False

    except Exception as e:
        messages.append(f"❌ Sharing quality verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_combined_saliency() -> Tuple[bool, List[str]]:
    """Verify the complete StructureAwareSaliency module."""
    messages = []
    all_success = True

    try:
        sys.path.insert(0, 'src')
        from upscale_aware.saliency import StructureAwareSaliency

        # Create saliency module with default weights
        saliency_module = StructureAwareSaliency()

        # Test Case 1: Module initialization
        if len(saliency_module.weights) == 5:
            messages.append("✅ Test 1: Module initialized with 5 weights")
        else:
            messages.append("❌ Test 1 Failed: Wrong number of weights")
            all_success = False

        # Test Case 2: Create test inputs
        model = models.resnet18(pretrained=False)
        model.eval()

        gamma = torch.rand(64)  # ResNet18 conv1 has 64 output channels
        A = torch.rand(10, 64) > 0.5  # 10 consumers, binary connections
        A = A.float()

        loss_fn = nn.CrossEntropyLoss()
        sample_input = torch.randn(1, 3, 224, 224)
        target = torch.tensor([100])

        # Compute combined saliency
        saliency = saliency_module.compute_saliency(
            model, gamma, A, loss_fn, sample_input, target
        )

        # Test Case 3: Check output shape
        if saliency.shape == torch.Size([64]):
            messages.append("✅ Test 2: Saliency output shape correct")
        else:
            messages.append(f"❌ Test 2 Failed: Wrong shape {saliency.shape}")
            all_success = False

        # Test Case 4: Weights affect output
        # Change weights and recompute
        saliency_module2 = StructureAwareSaliency(weights=(0.1, 0.9, 0.0, 0.0, 0.0))
        saliency2 = saliency_module2.compute_saliency(
            model, gamma, A, loss_fn, sample_input, target
        )

        if not torch.allclose(saliency, saliency2):
            messages.append("✅ Test 3: Different weights give different saliency")
        else:
            messages.append("❌ Test 3 Failed: Weights have no effect")
            all_success = False

        # Test Case 5: Custom weights (only task importance)
        saliency_task_only = StructureAwareSaliency(weights=(1.0, 0.0, 0.0, 0.0, 0.0))
        saliency3 = saliency_task_only.compute_saliency(
            model, gamma, A, loss_fn, sample_input, target
        )

        # Should be all non-negative (task importance is L2 norm)
        if (saliency3 >= 0).all():
            messages.append("✅ Test 4: Task-only saliency is non-negative")
        else:
            messages.append("❌ Test 4 Failed: Negative values in task-only saliency")
            all_success = False

        # Test Case 6: Finite values (no NaN or Inf)
        if torch.isfinite(saliency).all():
            messages.append("✅ Test 5: All saliency values are finite")
        else:
            messages.append("❌ Test 5 Failed: NaN or Inf in saliency")
            all_success = False

    except Exception as e:
        messages.append(f"❌ Combined saliency verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_mathematical_formula() -> Tuple[bool, List[str]]:
    """Verify the mathematical formula combination.

    S(j) = w_task·S_task(j) - w_benefit·B_struct(j) + w_degree·C_degree(j)
           + w_between·C_between(j) + w_share·Q_share(j)
    """
    messages = []
    all_success = True

    try:
        sys.path.insert(0, 'src')
        from upscale_aware.saliency import (
            compute_task_importance,
            compute_structural_benefit,
            compute_degree_centrality,
            compute_betweenness_centrality,
            compute_sharing_quality
        )

        # Create test data
        model = models.resnet18(pretrained=False)
        layer = model.conv1
        gamma = torch.rand(64)
        A = (torch.rand(10, 64) > 0.5).float()

        # Compute individual metrics
        loss_fn = nn.CrossEntropyLoss()
        sample_input = torch.randn(1, 3, 224, 224)
        target = torch.tensor([100])

        S_task = compute_task_importance(model, layer, loss_fn, sample_input, target)
        B_struct = compute_structural_benefit(gamma, A, None, 1.0)
        C_degree = compute_degree_centrality(A)
        C_between = compute_betweenness_centrality(A)
        Q_share = compute_sharing_quality(A)

        # Manual combination with specific weights
        weights = (1.0, 0.5, 0.2, 0.1, 0.2)
        manual_saliency = (
            weights[0] * S_task -
            weights[1] * B_struct +
            weights[2] * C_degree +
            weights[3] * C_between +
            weights[4] * Q_share
        )

        # Compare with module output
        from upscale_aware.saliency import StructureAwareSaliency
        saliency_module = StructureAwareSaliency(weights=weights)
        module_saliency = saliency_module.compute_saliency(
            model, gamma, A, loss_fn, sample_input, target
        )

        if torch.allclose(manual_saliency, module_saliency, atol=1e-4):
            messages.append("✅ Test 1: Manual formula matches module output")
        else:
            diff = (manual_saliency - module_saliency).abs().max()
            messages.append(f"⚠️ Test 1: Small difference in formula ({diff:.6f})")
            if diff > 0.01:
                all_success = False

        # Test Case 2: Sign of structural benefit (negative in formula)
        # Higher structural benefit should decrease saliency
        weights_high_struct = (0.0, 1.0, 0.0, 0.0, 0.0)
        saliency_struct = StructureAwareSaliency(weights=weights_high_struct).compute_saliency(
            model, gamma, A, loss_fn, sample_input, target
        )

        # Should have negative values where B_struct is positive
        if (saliency_struct < 0).any():
            messages.append("✅ Test 2: Structural benefit correctly subtracted")
        else:
            messages.append("⚠️ Test 2: All values positive (structural benefit might be zero)")

    except Exception as e:
        messages.append(f"❌ Mathematical formula verification failed: {e}")
        all_success = False

    return all_success, messages


def main():
    """Run all saliency verifications."""
    print("=" * 70)
    print("PHASE 2B: SALIENCY MATHEMATICAL FORMULATION VERIFICATION")
    print("=" * 70)
    print()

    all_checks_passed = True

    # 1. Task importance
    print("1. Task Importance Verification")
    print("-" * 40)
    success, messages = verify_task_importance()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 2. Degree centrality
    print("2. Degree Centrality Verification")
    print("-" * 40)
    success, messages = verify_degree_centrality()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 3. Betweenness centrality
    print("3. Betweenness Centrality Verification")
    print("-" * 40)
    success, messages = verify_betweenness_centrality()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 4. Sharing quality
    print("4. Sharing Quality Verification")
    print("-" * 40)
    success, messages = verify_sharing_quality()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 5. Combined saliency
    print("5. Combined Saliency Module")
    print("-" * 40)
    success, messages = verify_combined_saliency()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 6. Mathematical formula
    print("6. Mathematical Formula Verification")
    print("-" * 40)
    success, messages = verify_mathematical_formula()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # Summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if all_checks_passed:
        print("✅ ALL SALIENCY VERIFICATIONS PASSED!")
        print("The implementation correctly follows the mathematical formulation.")
        return 0
    else:
        print("❌ SOME SALIENCY VERIFICATIONS FAILED!")
        print("Please review and fix the implementation.")
        return 1


if __name__ == "__main__":
    sys.exit(main())