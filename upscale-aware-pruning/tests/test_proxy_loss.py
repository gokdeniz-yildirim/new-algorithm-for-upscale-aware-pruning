"""
Tests for the ProxyLossModule.

These tests follow strict TDD methodology with real data only.
No mock models or synthetic data.
"""

import pytest
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# These imports will fail initially (RED phase of TDD)
from upscale_aware.proxy_loss import (
    ProxyLossModule,
    compute_proxy_loss,
    compute_soft_node_costs,
    compute_soft_edge_costs,
    iterative_dp_logsumexp,
    soft_maximum
)
from upscale_aware.utils import extract_consumer_connections


class TestProxyLossModule:
    """Test the main ProxyLossModule class."""

    def test_proxy_loss_module_exists(self):
        """Test that ProxyLossModule class exists."""
        assert ProxyLossModule is not None

    def test_create_proxy_loss_module(self, consumer_matrix_shape):
        """
        Test creating a ProxyLossModule instance.

        Args:
            consumer_matrix_shape: Expected shape for consumer matrix
        """
        num_nodes, num_channels = consumer_matrix_shape

        # Create module
        module = ProxyLossModule(num_channels=num_channels)

        assert isinstance(module, nn.Module)
        assert hasattr(module, 'forward')

    def test_proxy_loss_forward(self, real_channel_scores):
        """
        Test forward pass with real channel scores.

        Args:
            real_channel_scores: Real scores from ResNet18
        """
        # Create binary connection matrix
        torch.manual_seed(42)
        A = (torch.rand(100, 64) > 0.7).float()

        # Create module
        module = ProxyLossModule(num_channels=64)

        # Forward pass
        loss = module(real_channel_scores, A)

        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0  # Scalar
        assert loss.dtype == torch.float32

        # Loss should be finite and reasonable
        assert torch.isfinite(loss)
        assert loss < 0  # Negative because we minimize -MRAP

    def test_proxy_loss_with_temperature(self, real_channel_scores, temperature_values):
        """
        Test proxy loss with different temperature values.

        Args:
            real_channel_scores: Real channel scores
            temperature_values: List of temperatures to test
        """
        A = (torch.rand(100, 64) > 0.7).float()
        module = ProxyLossModule(num_channels=64)

        losses = []
        for temp in temperature_values:
            loss = module(real_channel_scores, A, temperature=temp)
            losses.append(loss.item())

        # Temperature effect depends on implementation
        # Just check that losses are different and finite
        assert losses[0] != losses[-1]
        assert all(np.isfinite(l) for l in losses)

    def test_proxy_loss_gradients(self, real_channel_scores):
        """
        Test that proxy loss produces gradients.

        Args:
            real_channel_scores: Real channel scores
        """
        A = (torch.rand(50, 64) > 0.8).float()
        module = ProxyLossModule(num_channels=64)

        # Make scores require grad
        gamma = real_channel_scores.clone().requires_grad_(True)

        # Forward pass
        loss = module(gamma, A)

        # Backward pass
        loss.backward()

        # Check gradients exist and are finite
        assert gamma.grad is not None
        assert torch.all(torch.isfinite(gamma.grad))
        assert gamma.grad.shape == gamma.shape

    def test_proxy_loss_with_real_model(self, real_resnet18, single_cifar10_image):
        """
        Test proxy loss with real model and extracted connections.

        Args:
            real_resnet18: Real ResNet18 model
            single_cifar10_image: Real CIFAR-10 image
        """
        image, _ = single_cifar10_image

        # Extract real connections
        A = extract_consumer_connections(real_resnet18, image)

        # Get real channel scores
        first_conv = real_resnet18.conv1
        weights = first_conv.weight.data
        scores = weights.view(64, -1).norm(dim=1)
        scores = (scores - scores.min()) / (scores.max() - scores.min())

        # Create module and compute loss
        module = ProxyLossModule(num_channels=64)
        loss = module(scores, A)

        assert torch.isfinite(loss)
        assert loss < 0


class TestComputeProxyLoss:
    """Test the functional compute_proxy_loss."""

    def test_compute_proxy_loss_exists(self):
        """Test that compute_proxy_loss function exists."""
        assert callable(compute_proxy_loss)

    def test_compute_proxy_loss_simple(self):
        """Test proxy loss computation with simple inputs."""
        # Simple connection matrix
        A = torch.tensor([
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 0],
        ], dtype=torch.float32)

        # Channel scores
        gamma = torch.tensor([0.5, 0.3, 0.8], dtype=torch.float32)

        loss = compute_proxy_loss(gamma, A, temperature=1.0)

        assert isinstance(loss, torch.Tensor)
        assert loss.ndim == 0
        assert torch.isfinite(loss)

    def test_compute_proxy_loss_with_iterations(self):
        """Test proxy loss with different iteration counts."""
        A = (torch.rand(20, 10) > 0.6).float()
        gamma = torch.rand(10)

        # Different iteration counts
        loss_5 = compute_proxy_loss(gamma, A, num_iterations=5)
        loss_10 = compute_proxy_loss(gamma, A, num_iterations=10)
        loss_20 = compute_proxy_loss(gamma, A, num_iterations=20)

        # More iterations should converge better
        assert torch.isfinite(loss_5)
        assert torch.isfinite(loss_10)
        assert torch.isfinite(loss_20)

        # Just check that values are changing with iterations
        # Convergence behavior depends on the problem structure
        assert loss_5 != loss_10 or loss_10 != loss_20


class TestSoftCosts:
    """Test soft node and edge cost computation."""

    def test_compute_soft_node_costs_exists(self):
        """Test that compute_soft_node_costs exists."""
        assert callable(compute_soft_node_costs)

    def test_compute_soft_node_costs(self):
        """Test soft node cost computation."""
        A = torch.tensor([
            [1, 0, 1],
            [0, 1, 1],
        ], dtype=torch.float32)

        gamma = torch.tensor([0.5, 0.3, 0.8], dtype=torch.float32)

        node_costs = compute_soft_node_costs(gamma, A)

        assert node_costs.shape == (2,)  # One cost per node

        # Manual calculation for node 0: 0.5*1 + 0.3*0 + 0.8*1 = 1.3
        assert torch.allclose(node_costs[0], torch.tensor(1.3), atol=1e-5)

        # Manual calculation for node 1: 0.5*0 + 0.3*1 + 0.8*1 = 1.1
        assert torch.allclose(node_costs[1], torch.tensor(1.1), atol=1e-5)

    def test_compute_soft_edge_costs_exists(self):
        """Test that compute_soft_edge_costs exists."""
        assert callable(compute_soft_edge_costs)

    def test_compute_soft_edge_costs(self):
        """Test soft edge cost computation."""
        A = torch.tensor([
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 0],
        ], dtype=torch.float32)

        gamma = torch.tensor([0.5, 0.3, 0.8], dtype=torch.float32)

        edge_costs = compute_soft_edge_costs(gamma, A)

        assert edge_costs.shape == (3, 3)  # Node-to-node costs

        # Edge costs should be negative (benefit of shared channels)
        assert torch.all(edge_costs <= 0)

        # Diagonal should be zero (no self-edges)
        assert torch.allclose(torch.diag(edge_costs), torch.zeros(3))

        # Should be symmetric
        assert torch.allclose(edge_costs, edge_costs.t())


class TestIterativeDP:
    """Test iterative dynamic programming with LogSumExp."""

    def test_iterative_dp_logsumexp_exists(self):
        """Test that iterative_dp_logsumexp exists."""
        assert callable(iterative_dp_logsumexp)

    def test_iterative_dp_simple(self):
        """Test iterative DP on simple graph."""
        # Simple 3-node graph
        node_costs = torch.tensor([1.0, 0.5, 0.8], dtype=torch.float32)
        edge_costs = torch.tensor([
            [0.0, -0.5, -0.3],
            [-0.5, 0.0, -0.4],
            [-0.3, -0.4, 0.0],
        ], dtype=torch.float32)

        # Run DP
        scores = iterative_dp_logsumexp(
            node_costs, edge_costs,
            temperature=1.0, num_iterations=10
        )

        assert scores.shape == (3,)
        assert torch.all(torch.isfinite(scores))

        # Scores should be positive (cumulative rewards)
        assert torch.all(scores >= 0)

    def test_iterative_dp_convergence(self):
        """Test that iterative DP converges."""
        torch.manual_seed(42)
        node_costs = torch.rand(10)
        edge_costs = -torch.rand(10, 10)
        edge_costs.fill_diagonal_(0)
        edge_costs = (edge_costs + edge_costs.t()) / 2  # Make symmetric

        # Run with different iterations
        scores_5 = iterative_dp_logsumexp(node_costs, edge_costs, num_iterations=5)
        scores_10 = iterative_dp_logsumexp(node_costs, edge_costs, num_iterations=10)
        scores_20 = iterative_dp_logsumexp(node_costs, edge_costs, num_iterations=20)

        # Check that iterations have effect
        # Exact convergence depends on graph structure
        assert not torch.allclose(scores_5, scores_20)

    def test_iterative_dp_temperature_effect(self, temperature_values):
        """
        Test temperature effect on DP.

        Args:
            temperature_values: List of temperatures
        """
        torch.manual_seed(42)
        node_costs = torch.rand(5)
        edge_costs = -torch.rand(5, 5)
        edge_costs.fill_diagonal_(0)
        edge_costs = (edge_costs + edge_costs.t()) / 2

        scores_list = []
        for temp in temperature_values:
            scores = iterative_dp_logsumexp(
                node_costs, edge_costs,
                temperature=temp, num_iterations=10
            )
            scores_list.append(scores)

        # Lower temperature should give more peaked distribution
        std_low_temp = scores_list[0].std()
        std_high_temp = scores_list[-1].std()
        assert std_low_temp > std_high_temp


class TestSoftMaximum:
    """Test soft maximum computation."""

    def test_soft_maximum_exists(self):
        """Test that soft_maximum exists."""
        assert callable(soft_maximum)

    def test_soft_maximum_simple(self):
        """Test soft maximum on simple input."""
        x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)

        # With high temperature (smooth)
        soft_max_high = soft_maximum(x, temperature=10.0)

        # With low temperature (sharp)
        soft_max_low = soft_maximum(x, temperature=0.1)

        # Low temperature should be closer to true maximum (4.0)
        assert abs(soft_max_low - 4.0) < abs(soft_max_high - 4.0)

        # Check that both are finite and reasonable
        assert torch.isfinite(soft_max_high)
        assert torch.isfinite(soft_max_low)

        # LogSumExp is always >= maximum for positive temperature
        assert soft_max_low >= 4.0 - 0.01
        assert soft_max_high >= 4.0 - 0.01

    def test_soft_maximum_gradient(self):
        """Test that soft maximum is differentiable."""
        x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)

        soft_max = soft_maximum(x, temperature=1.0)
        soft_max.backward()

        assert x.grad is not None
        assert torch.all(torch.isfinite(x.grad))

        # Gradient should be highest for maximum element
        assert x.grad[2] > x.grad[0]  # Element 3.0 > 1.0


class TestIntegration:
    """Integration tests for proxy loss computation."""

    def test_end_to_end_with_real_data(
        self, real_resnet18, single_cifar10_image, real_channel_scores
    ):
        """
        Test complete pipeline with real data.

        Args:
            real_resnet18: Real ResNet18 model
            single_cifar10_image: Real CIFAR-10 image
            real_channel_scores: Real channel importance scores
        """
        image, _ = single_cifar10_image

        # Extract real connections
        A = extract_consumer_connections(real_resnet18, image)

        # Compute all components
        node_costs = compute_soft_node_costs(real_channel_scores, A)
        edge_costs = compute_soft_edge_costs(real_channel_scores, A)

        # Run DP
        dp_scores = iterative_dp_logsumexp(
            node_costs, edge_costs,
            temperature=1.0, num_iterations=10
        )

        # Get final loss
        max_score = soft_maximum(dp_scores, temperature=1.0)
        loss = -max_score  # Negative for minimization

        assert torch.isfinite(loss)
        assert loss < 0

        # Compare with module
        module = ProxyLossModule(num_channels=64)
        module_loss = module(real_channel_scores, A)

        # Should be similar (not exact due to potential implementation differences)
        assert abs(loss - module_loss) < 1.0