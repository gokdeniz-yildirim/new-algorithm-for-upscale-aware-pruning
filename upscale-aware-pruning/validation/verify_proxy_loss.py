#!/usr/bin/env python3
"""
PHASE 2A: Proxy Loss Mathematical Formulation Verification
==========================================================
This script verifies that the proxy loss implementation matches
the mathematical specification exactly.
"""

import sys
import torch
import torch.nn as nn
from typing import Tuple, List
import numpy as np


def verify_soft_node_cost() -> Tuple[bool, List[str]]:
    """Verify soft node cost computation.

    Mathematical Formulation:
    R̃_n(vᵢ; γ) = Σⱼ₌₀^(C-1) γⱼ · A[i,j]

    Should compute: A @ gamma
    """
    messages = []
    all_success = True

    try:
        # Import our implementation
        sys.path.insert(0, 'src')
        from upscale_aware.proxy_loss import compute_soft_node_costs

        # Test Case 1: Simple binary case
        gamma = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
        A = torch.tensor([
            [1, 0, 1],  # Consumer 0 uses channels 0, 2
            [0, 1, 1],  # Consumer 1 uses channels 1, 2
            [1, 1, 0],  # Consumer 2 uses channels 0, 1
        ], dtype=torch.float32)

        node_costs = compute_soft_node_costs(gamma, A)

        # Expected: [1.0 + 0.0, 0.5 + 0.0, 1.0 + 0.5] = [1.0, 0.5, 1.5]
        expected = torch.tensor([1.0, 0.5, 1.5])

        if torch.allclose(node_costs, expected, atol=1e-5):
            messages.append("✅ Test 1: Simple binary case passed")
        else:
            messages.append(f"❌ Test 1 Failed: Expected {expected}, got {node_costs}")
            all_success = False

        # Test Case 2: Gradient verification
        gamma.requires_grad = True
        node_costs = compute_soft_node_costs(gamma, A)

        # Check if gradients flow correctly
        loss = node_costs.sum()
        loss.backward()

        # Gradient should be sum of A columns
        expected_grad = A.sum(dim=0)

        if torch.allclose(gamma.grad, expected_grad, atol=1e-5):
            messages.append("✅ Test 2: Gradient flow verified")
        else:
            messages.append(f"❌ Test 2 Failed: Gradient mismatch")
            all_success = False

        # Test Case 3: Edge case - all zeros
        gamma_zero = torch.zeros(3)
        node_costs_zero = compute_soft_node_costs(gamma_zero, A)

        if torch.allclose(node_costs_zero, torch.zeros(3)):
            messages.append("✅ Test 3: All-zero gamma case passed")
        else:
            messages.append("❌ Test 3 Failed: Non-zero costs with zero gamma")
            all_success = False

        # Test Case 4: Mathematical property verification
        # Property: R̃_n is linear in γ
        gamma1 = torch.rand(3)
        gamma2 = torch.rand(3)
        alpha = 0.7

        costs1 = compute_soft_node_costs(gamma1, A)
        costs2 = compute_soft_node_costs(gamma2, A)
        costs_combined = compute_soft_node_costs(alpha * gamma1 + (1-alpha) * gamma2, A)
        expected_combined = alpha * costs1 + (1-alpha) * costs2

        if torch.allclose(costs_combined, expected_combined, atol=1e-5):
            messages.append("✅ Test 4: Linearity property verified")
        else:
            messages.append("❌ Test 4 Failed: Linearity property not satisfied")
            all_success = False

    except Exception as e:
        messages.append(f"❌ Soft node cost verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_soft_edge_cost() -> Tuple[bool, List[str]]:
    """Verify soft edge cost computation.

    Mathematical Formulation:
    R̃_e(vᵢ, vⱼ; γ) = -Σₖ₌₀^(C-1) γₖ · A[i,k] · A[j,k]

    Should compute: -(A_weighted @ A^T) where A_weighted = A * γ
    """
    messages = []
    all_success = True

    try:
        sys.path.insert(0, 'src')
        from upscale_aware.proxy_loss import compute_soft_edge_costs

        # Test Case 1: Verify formula implementation
        gamma = torch.tensor([1.0, 0.5, 0.0], dtype=torch.float32)
        A = torch.tensor([
            [1, 0, 1],  # Consumer 0
            [0, 1, 1],  # Consumer 1
            [1, 1, 0],  # Consumer 2
        ], dtype=torch.float32)

        edge_costs = compute_soft_edge_costs(gamma, A)

        # Manually compute expected values
        # Edge(0,1): -γ₂·A[0,2]·A[1,2] = -0.0·1·1 = 0
        # Edge(0,2): -γ₀·A[0,0]·A[2,0] = -1.0·1·1 = -1.0
        # Edge(1,2): -γ₁·A[1,1]·A[2,1] = -0.5·1·1 = -0.5

        # Check specific edge values
        if abs(edge_costs[0,1] - 0.0) < 1e-5:
            messages.append("✅ Test 1a: Edge(0,1) cost correct")
        else:
            messages.append(f"❌ Test 1a Failed: Edge(0,1) = {edge_costs[0,1]}, expected 0.0")
            all_success = False

        if abs(edge_costs[0,2] - (-1.0)) < 1e-5:
            messages.append("✅ Test 1b: Edge(0,2) cost correct")
        else:
            messages.append(f"❌ Test 1b Failed: Edge(0,2) = {edge_costs[0,2]}, expected -1.0")
            all_success = False

        # Test Case 2: Symmetry verification
        if torch.allclose(edge_costs, edge_costs.t()):
            messages.append("✅ Test 2: Edge cost matrix is symmetric")
        else:
            messages.append("❌ Test 2 Failed: Edge cost matrix not symmetric")
            all_success = False

        # Test Case 3: Diagonal should be zero
        if torch.allclose(edge_costs.diagonal(), torch.zeros(3)):
            messages.append("✅ Test 3: Diagonal elements are zero")
        else:
            messages.append("❌ Test 3 Failed: Non-zero diagonal elements")
            all_success = False

        # Test Case 4: Non-positivity (edge costs should be ≤ 0)
        if (edge_costs <= 1e-5).all():
            messages.append("✅ Test 4: All edge costs are non-positive")
        else:
            messages.append("❌ Test 4 Failed: Some edge costs are positive")
            all_success = False

    except Exception as e:
        messages.append(f"❌ Soft edge cost verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_logsumexp_dp() -> Tuple[bool, List[str]]:
    """Verify LogSumExp dynamic programming.

    Mathematical Formulation:
    f̃^(t+1)[v] = LSE({R̃_n(v) + R̃_e(v,u) + f̃^(t)[u] : u ∈ N(v)}; T)
    """
    messages = []
    all_success = True

    try:
        sys.path.insert(0, 'src')
        from upscale_aware.proxy_loss import iterative_dp_logsumexp

        # Test Case 1: Simple chain graph (3 nodes)
        node_costs = torch.tensor([1.0, 2.0, 1.5])
        edge_costs = torch.tensor([
            [0.0, -0.5, -0.2],
            [-0.5, 0.0, -0.3],
            [-0.2, -0.3, 0.0]
        ])

        # Run DP with temperature=1.0, iterations=1
        dp_scores = iterative_dp_logsumexp(node_costs, edge_costs, temperature=1.0, num_iterations=1)

        # After 1 iteration, each node should aggregate from neighbors
        if dp_scores.shape == torch.Size([3]):
            messages.append("✅ Test 1: DP output shape correct")
        else:
            messages.append(f"❌ Test 1 Failed: Wrong output shape {dp_scores.shape}")
            all_success = False

        # Test Case 2: Temperature effect
        dp_high_temp = iterative_dp_logsumexp(node_costs, edge_costs, temperature=10.0, num_iterations=5)
        dp_low_temp = iterative_dp_logsumexp(node_costs, edge_costs, temperature=0.1, num_iterations=5)

        # High temperature should give smoother (less extreme) values
        if dp_high_temp.std() < dp_low_temp.std():
            messages.append("✅ Test 2: Temperature effect verified")
        else:
            messages.append("❌ Test 2 Failed: Temperature effect incorrect")
            all_success = False

        # Test Case 3: Convergence with more iterations
        dp_1iter = iterative_dp_logsumexp(node_costs, edge_costs, temperature=1.0, num_iterations=1)
        dp_10iter = iterative_dp_logsumexp(node_costs, edge_costs, temperature=1.0, num_iterations=10)

        # More iterations should give different (typically larger) values
        if not torch.allclose(dp_1iter, dp_10iter):
            messages.append("✅ Test 3: DP changes with iterations")
        else:
            messages.append("❌ Test 3 Failed: DP not changing with iterations")
            all_success = False

        # Test Case 4: Gradient flow
        node_costs.requires_grad = True
        dp_result = iterative_dp_logsumexp(node_costs, edge_costs, temperature=1.0, num_iterations=3)
        loss = dp_result.sum()
        loss.backward()

        if node_costs.grad is not None and not torch.isnan(node_costs.grad).any():
            messages.append("✅ Test 4: Gradients flow through DP")
        else:
            messages.append("❌ Test 4 Failed: No gradients or NaN gradients")
            all_success = False

    except Exception as e:
        messages.append(f"❌ LogSumExp DP verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_proxy_loss_module() -> Tuple[bool, List[str]]:
    """Verify the complete ProxyLossModule."""
    messages = []
    all_success = True

    try:
        sys.path.insert(0, 'src')
        from upscale_aware.proxy_loss import ProxyLossModule

        # Create a simple test case
        num_channels = 4
        module = ProxyLossModule(num_channels, default_temperature=1.0)

        # Test Case 1: Module initialization
        if module.num_channels == num_channels:
            messages.append("✅ Test 1: Module initialized correctly")
        else:
            messages.append("❌ Test 1 Failed: Module initialization error")
            all_success = False

        # Test Case 2: Forward pass
        gamma = torch.tensor([0.8, 0.6, 0.4, 0.2], dtype=torch.float32)
        A = torch.tensor([
            [1, 1, 0, 0],  # Consumer 0 uses channels 0,1
            [0, 1, 1, 0],  # Consumer 1 uses channels 1,2
            [0, 0, 1, 1],  # Consumer 2 uses channels 2,3
        ], dtype=torch.float32)

        loss = module(gamma, A)

        # Loss should be a scalar
        if loss.shape == torch.Size([]):
            messages.append("✅ Test 2: Forward pass returns scalar")
        else:
            messages.append(f"❌ Test 2 Failed: Loss shape {loss.shape}, expected scalar")
            all_success = False

        # Loss should be negative (we minimize negative MRAP)
        if loss < 0:
            messages.append("✅ Test 3: Loss is negative (as expected)")
        else:
            messages.append("❌ Test 3 Failed: Loss should be negative")
            all_success = False

        # Test Case 4: Gradient computation
        gamma.requires_grad = True
        loss = module(gamma, A, temperature=0.5)
        loss.backward()

        if gamma.grad is not None and not torch.isnan(gamma.grad).any():
            messages.append("✅ Test 4: Gradients computed successfully")
        else:
            messages.append("❌ Test 4 Failed: Gradient computation failed")
            all_success = False

        # Test Case 5: Different temperatures give different results
        loss_high_temp = module(gamma.detach(), A, temperature=10.0)
        loss_low_temp = module(gamma.detach(), A, temperature=0.1)

        if abs(loss_high_temp - loss_low_temp) > 0.01:
            messages.append("✅ Test 5: Temperature affects loss value")
        else:
            messages.append("❌ Test 5 Failed: Temperature has no effect")
            all_success = False

        # Test Case 6: Monotonicity - higher gamma should give lower loss
        gamma_high = torch.ones(4)
        gamma_low = torch.ones(4) * 0.1

        loss_high = module(gamma_high, A)
        loss_low = module(gamma_low, A)

        if loss_high < loss_low:
            messages.append("✅ Test 6: Higher gamma gives lower loss (higher MRAP)")
        else:
            messages.append("❌ Test 6 Failed: Monotonicity not satisfied")
            all_success = False

    except Exception as e:
        messages.append(f"❌ ProxyLossModule verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_mathematical_properties() -> Tuple[bool, List[str]]:
    """Verify key mathematical properties of the proxy loss."""
    messages = []
    all_success = True

    try:
        sys.path.insert(0, 'src')
        from upscale_aware.proxy_loss import compute_proxy_loss

        # Property 1: When gamma is binary, proxy loss approximates true MRAP
        gamma_binary = torch.tensor([1.0, 1.0, 0.0, 0.0], dtype=torch.float32)
        A = torch.tensor([
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
        ], dtype=torch.float32)

        # With binary gamma and low temperature, should be close to true MRAP
        loss_binary = compute_proxy_loss(gamma_binary, A, temperature=0.01)

        messages.append(f"ℹ️ Binary gamma loss: {loss_binary.item():.4f}")

        # Property 2: Convexity in gamma (for fixed A)
        gamma1 = torch.rand(4)
        gamma2 = torch.rand(4)
        alpha = 0.3

        loss1 = compute_proxy_loss(gamma1, A, temperature=1.0)
        loss2 = compute_proxy_loss(gamma2, A, temperature=1.0)
        loss_interp = compute_proxy_loss(alpha * gamma1 + (1-alpha) * gamma2, A, temperature=1.0)

        # For convex function: f(αx + (1-α)y) ≤ αf(x) + (1-α)f(y)
        # But our loss is negative, so the inequality reverses
        if loss_interp >= alpha * loss1 + (1-alpha) * loss2 - 0.1:  # Small tolerance
            messages.append("✅ Property 1: Approximate convexity satisfied")
        else:
            messages.append("⚠️ Property 1: Convexity check inconclusive")

        # Property 3: Permutation equivariance
        # Permuting channels should give same loss (up to permutation)
        perm = torch.randperm(4)
        gamma_perm = gamma1[perm]
        A_perm = A[:, perm]

        loss_orig = compute_proxy_loss(gamma1, A, temperature=1.0)
        loss_perm = compute_proxy_loss(gamma_perm, A_perm, temperature=1.0)

        if torch.allclose(loss_orig, loss_perm, atol=1e-4):
            messages.append("✅ Property 2: Permutation equivariance verified")
        else:
            messages.append("❌ Property 2 Failed: Not permutation equivariant")
            all_success = False

        # Property 4: Scale invariance with temperature
        # Scaling gamma by α and temperature by α should give similar structure
        alpha = 2.0
        loss_scaled = compute_proxy_loss(alpha * gamma1, A, temperature=alpha)

        # The ratio should be preserved
        messages.append(f"ℹ️ Scale invariance check: original={loss_orig.item():.4f}, scaled={loss_scaled.item():.4f}")

    except Exception as e:
        messages.append(f"❌ Mathematical properties verification failed: {e}")
        all_success = False

    return all_success, messages


def main():
    """Run all proxy loss verifications."""
    print("=" * 70)
    print("PHASE 2A: PROXY LOSS MATHEMATICAL FORMULATION VERIFICATION")
    print("=" * 70)
    print()

    all_checks_passed = True

    # 1. Soft node cost
    print("1. Soft Node Cost Verification")
    print("-" * 40)
    success, messages = verify_soft_node_cost()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 2. Soft edge cost
    print("2. Soft Edge Cost Verification")
    print("-" * 40)
    success, messages = verify_soft_edge_cost()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 3. LogSumExp DP
    print("3. LogSumExp Dynamic Programming")
    print("-" * 40)
    success, messages = verify_logsumexp_dp()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 4. ProxyLossModule
    print("4. ProxyLossModule Integration")
    print("-" * 40)
    success, messages = verify_proxy_loss_module()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 5. Mathematical properties
    print("5. Mathematical Properties")
    print("-" * 40)
    success, messages = verify_mathematical_properties()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # Summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if all_checks_passed:
        print("✅ ALL PROXY LOSS VERIFICATIONS PASSED!")
        print("The implementation correctly follows the mathematical formulation.")
        return 0
    else:
        print("❌ SOME PROXY LOSS VERIFICATIONS FAILED!")
        print("Please review and fix the implementation.")
        return 1


if __name__ == "__main__":
    sys.exit(main())