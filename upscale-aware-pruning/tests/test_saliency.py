"""
Tests for Structure-Aware Saliency Module.

This module tests the multi-metric saliency computation that combines:
1. Task importance (gradient-based)
2. Structural benefit (MRAP impact)
3. Degree centrality
4. Betweenness centrality
5. Sharing quality

CRITICAL: Uses REAL data only - NO mocks!
"""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# These imports will fail initially (RED phase of TDD)
from upscale_aware.saliency import (
    StructureAwareSaliency,
    compute_task_importance,
    compute_structural_benefit,
    compute_degree_centrality,
    compute_betweenness_centrality,
    compute_sharing_quality,
)
from upscale_aware.utils import extract_consumer_connections
from upscale_aware.proxy_loss import ProxyLossModule


@pytest.fixture
def real_consumer_connections(real_resnet18, single_cifar100_image):
    """Get REAL consumer connections from UPSCALE trace."""
    image, _ = single_cifar100_image
    A = extract_consumer_connections(real_resnet18, image)
    return A


class TestStructureAwareSaliency:
    """Test the main StructureAwareSaliency class."""

    @pytest.fixture
    def saliency_module(self):
        """Create saliency module with default weights."""
        weights = (1.0, 0.5, 0.2, 0.1, 0.2)  # Default weights
        return StructureAwareSaliency(weights=weights)

    def test_saliency_module_exists(self):
        """Test that StructureAwareSaliency class exists."""
        assert StructureAwareSaliency is not None

    def test_create_saliency_module(self):
        """Test creating saliency module."""
        weights = (1.0, 0.5, 0.2, 0.1, 0.2)
        module = StructureAwareSaliency(weights=weights)

        assert isinstance(module, StructureAwareSaliency)
        assert hasattr(module, 'compute_saliency')
        assert module.weights == weights

    def test_compute_saliency_shape(
        self,
        saliency_module,
        real_resnet18,
        single_cifar100_image,
        real_consumer_connections
    ):
        """Test saliency computation returns correct shape."""
        image, label = single_cifar100_image
        n_channels = real_consumer_connections.shape[1]
        gamma = torch.rand(n_channels, requires_grad=True)

        # Compute saliency
        saliency = saliency_module.compute_saliency(
            model=real_resnet18,
            gamma=gamma,
            A=real_consumer_connections,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=image,
            target=torch.tensor([label])
        )

        # Assertions
        assert isinstance(saliency, torch.Tensor)
        assert saliency.shape == (n_channels,)
        assert torch.isfinite(saliency).all()
        assert not torch.isnan(saliency).any()

    def test_compute_saliency_real_data(
        self,
        saliency_module,
        real_resnet18,
        single_cifar100_image,
        real_consumer_connections
    ):
        """Test saliency with REAL data (NO mocks!)."""
        image, label = single_cifar100_image
        n_channels = real_consumer_connections.shape[1]
        gamma = torch.rand(n_channels, requires_grad=True)

        # This should use REAL ResNet18, REAL CIFAR-100, REAL connections
        saliency = saliency_module.compute_saliency(
            model=real_resnet18,
            gamma=gamma,
            A=real_consumer_connections,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=image,
            target=torch.tensor([label])
        )

        # Should produce meaningful scores (not all zeros/ones)
        assert saliency.std() > 0.01  # Some variance
        assert (saliency != 0).any()  # Not all zeros
        assert not torch.allclose(saliency, saliency[0])  # Not all same value

    def test_saliency_weights_effect(
        self,
        real_resnet18,
        single_cifar100_image,
        real_consumer_connections
    ):
        """Test that different weights produce different saliencies."""
        image, label = single_cifar100_image
        n_channels = real_consumer_connections.shape[1]
        gamma = torch.rand(n_channels, requires_grad=True)

        # Create modules with different weights
        weights1 = (1.0, 0.0, 0.0, 0.0, 0.0)  # Task only
        weights2 = (0.0, 1.0, 0.0, 0.0, 0.0)  # Structure only
        weights3 = (0.5, 0.5, 0.0, 0.0, 0.0)  # Mixed

        module1 = StructureAwareSaliency(weights=weights1)
        module2 = StructureAwareSaliency(weights=weights2)
        module3 = StructureAwareSaliency(weights=weights3)

        # Compute saliencies
        saliency1 = module1.compute_saliency(
            model=real_resnet18, gamma=gamma, A=real_consumer_connections,
            task_loss_fn=nn.CrossEntropyLoss(), sample_input=image,
            target=torch.tensor([label])
        )

        saliency2 = module2.compute_saliency(
            model=real_resnet18, gamma=gamma, A=real_consumer_connections,
            task_loss_fn=nn.CrossEntropyLoss(), sample_input=image,
            target=torch.tensor([label])
        )

        saliency3 = module3.compute_saliency(
            model=real_resnet18, gamma=gamma, A=real_consumer_connections,
            task_loss_fn=nn.CrossEntropyLoss(), sample_input=image,
            target=torch.tensor([label])
        )

        # Different weights should produce different results
        assert not torch.allclose(saliency1, saliency2)
        assert not torch.allclose(saliency1, saliency3)
        assert not torch.allclose(saliency2, saliency3)


class TestTaskImportance:
    """Test task importance computation (gradient-based)."""

    def test_compute_task_importance_exists(self):
        """Test that compute_task_importance function exists."""
        assert callable(compute_task_importance)

    def test_compute_task_importance_shape(
        self, real_resnet18, single_cifar100_image
    ):
        """Test task importance computation shape."""
        image, label = single_cifar100_image

        # Get first conv layer
        first_conv = real_resnet18.conv1
        n_channels = first_conv.out_channels  # 64 for ResNet18

        # Compute task importance
        task_importance = compute_task_importance(
            model=real_resnet18,
            layer=first_conv,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=image,
            target=torch.tensor([label])
        )

        # Assertions
        assert isinstance(task_importance, torch.Tensor)
        assert task_importance.shape == (n_channels,)
        assert (task_importance >= 0).all()  # Gradient norms are non-negative

    def test_task_importance_gradient_based(
        self, real_resnet18, single_cifar100_image
    ):
        """Test task importance uses real gradients."""
        image, label = single_cifar100_image
        first_conv = real_resnet18.conv1

        task_importance = compute_task_importance(
            model=real_resnet18,
            layer=first_conv,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=image,
            target=torch.tensor([label])
        )

        # Should have non-zero gradients for most channels
        assert task_importance.sum() > 0
        assert task_importance.std() > 0  # Some variance
        assert (task_importance > 0).sum() > 10  # Many channels have gradients


class TestStructuralBenefit:
    """Test structural benefit computation (MRAP impact)."""

    def test_compute_structural_benefit_exists(self):
        """Test that compute_structural_benefit function exists."""
        assert callable(compute_structural_benefit)

    def test_compute_structural_benefit_shape(
        self, real_consumer_connections, real_channel_scores
    ):
        """Test structural benefit computation shape."""
        n_channels = real_consumer_connections.shape[1]
        gamma = real_channel_scores.clone().requires_grad_(True)

        # Create proxy loss module
        proxy_loss = ProxyLossModule(num_channels=n_channels)

        # Compute structural benefit
        structural_benefit = compute_structural_benefit(
            gamma=gamma,
            A=real_consumer_connections,
            proxy_loss_module=proxy_loss,
            temperature=1.0
        )

        assert isinstance(structural_benefit, torch.Tensor)
        assert structural_benefit.shape == (n_channels,)
        assert torch.isfinite(structural_benefit).all()

    def test_structural_benefit_meaningful(
        self, real_consumer_connections, real_channel_scores
    ):
        """Test that structural benefit produces meaningful values."""
        n_channels = real_consumer_connections.shape[1]
        gamma = real_channel_scores.clone().requires_grad_(True)
        proxy_loss = ProxyLossModule(num_channels=n_channels)

        structural_benefit = compute_structural_benefit(
            gamma=gamma,
            A=real_consumer_connections,
            proxy_loss_module=proxy_loss,
            temperature=1.0
        )

        # Should have variance (different channels have different impact)
        assert structural_benefit.std() > 0.001
        # Some channels should have positive benefit
        assert (structural_benefit > 0).any()


class TestDegreeCentrality:
    """Test degree centrality computation."""

    def test_compute_degree_centrality_exists(self):
        """Test that compute_degree_centrality function exists."""
        assert callable(compute_degree_centrality)

    def test_compute_degree_centrality_shape(self, real_consumer_connections):
        """Test degree centrality computation shape."""
        n_channels = real_consumer_connections.shape[1]

        degree_centrality = compute_degree_centrality(real_consumer_connections)

        assert isinstance(degree_centrality, torch.Tensor)
        assert degree_centrality.shape == (n_channels,)
        assert (degree_centrality >= 0).all()  # Non-negative
        assert (degree_centrality <= 1).all()  # Normalized

    def test_degree_centrality_correctness(self):
        """Test degree centrality computation correctness."""
        # Create simple test case
        A = torch.tensor([
            [1, 0, 1],  # Node 0 uses channels 0, 2
            [0, 1, 1],  # Node 1 uses channels 1, 2
            [1, 1, 0],  # Node 2 uses channels 0, 1
        ], dtype=torch.float32)

        degree_centrality = compute_degree_centrality(A)

        # Channel 0: used by nodes 0, 2 -> degree = 2
        # Channel 1: used by nodes 1, 2 -> degree = 2
        # Channel 2: used by nodes 0, 1 -> degree = 2
        # All normalized by max degree (2)

        expected = torch.tensor([1.0, 1.0, 1.0])
        assert torch.allclose(degree_centrality, expected)


class TestBetweennessCentrality:
    """Test betweenness centrality computation."""

    def test_compute_betweenness_centrality_exists(self):
        """Test that compute_betweenness_centrality function exists."""
        assert callable(compute_betweenness_centrality)

    def test_compute_betweenness_centrality_shape(self, real_consumer_connections):
        """Test betweenness centrality computation shape."""
        n_channels = real_consumer_connections.shape[1]

        betweenness_centrality = compute_betweenness_centrality(
            real_consumer_connections
        )

        assert isinstance(betweenness_centrality, torch.Tensor)
        assert betweenness_centrality.shape == (n_channels,)
        assert (betweenness_centrality >= 0).all()  # Non-negative
        assert (betweenness_centrality <= 1).all()  # Normalized

    def test_betweenness_centrality_simple(self):
        """Test betweenness centrality on simple graph."""
        # Linear chain: channel 1 is between 0 and 2
        A = torch.tensor([
            [1, 1, 0],  # Node 0 -> channels 0, 1
            [0, 1, 1],  # Node 1 -> channels 1, 2
        ], dtype=torch.float32)

        betweenness = compute_betweenness_centrality(A)

        # Channel 1 should have highest betweenness (connects 0 and 2)
        assert betweenness[1] >= betweenness[0]
        assert betweenness[1] >= betweenness[2]


class TestSharingQuality:
    """Test sharing quality computation."""

    def test_compute_sharing_quality_exists(self):
        """Test that compute_sharing_quality function exists."""
        assert callable(compute_sharing_quality)

    def test_compute_sharing_quality_shape(self, real_consumer_connections):
        """Test sharing quality computation shape."""
        n_channels = real_consumer_connections.shape[1]

        sharing_quality = compute_sharing_quality(real_consumer_connections)

        assert isinstance(sharing_quality, torch.Tensor)
        assert sharing_quality.shape == (n_channels,)
        assert (sharing_quality >= 0).all()  # Variance is non-negative

    def test_sharing_quality_correctness(self):
        """Test sharing quality computation correctness."""
        # Create test cases
        # Channel 0: evenly shared (low variance)
        # Channel 1: unevenly shared (high variance)
        A = torch.tensor([
            [1, 1],  # Node 0
            [1, 0],  # Node 1
            [1, 0],  # Node 2
        ], dtype=torch.float32)

        sharing_quality = compute_sharing_quality(A)

        # Channel 0: all nodes use it (variance = 0)
        # Channel 1: only node 0 uses it (higher variance)
        assert sharing_quality[0] < sharing_quality[1]