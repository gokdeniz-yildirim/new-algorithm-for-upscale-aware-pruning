"""
Integration tests for Structure-Aware Saliency Module.

These tests verify the integration of saliency computation with:
1. ProxyLossModule (MRAP approximation)
2. UPSCALE consumer connections
3. Real models and datasets
4. End-to-end pruning workflow
"""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from upscale_aware.saliency import (
    StructureAwareSaliency,
    compute_task_importance,
    compute_structural_benefit,
    compute_degree_centrality,
    compute_betweenness_centrality,
    compute_sharing_quality,
)
from upscale_aware.proxy_loss import ProxyLossModule
from upscale_aware.utils import extract_consumer_connections


class TestSaliencyIntegration:
    """Integration tests for saliency module."""

    def test_saliency_with_proxy_loss_integration(
        self, real_resnet18, single_cifar100_image, real_channel_scores
    ):
        """Test saliency computation integrated with proxy loss."""
        image, label = single_cifar100_image

        # Extract real connections
        A = extract_consumer_connections(real_resnet18, image)
        n_channels = A.shape[1]

        # Create proxy loss module
        proxy_loss = ProxyLossModule(num_channels=n_channels)

        # Create saliency module
        saliency_module = StructureAwareSaliency(weights=(1.0, 0.5, 0.2, 0.1, 0.2))

        # Compute saliency with proxy loss integration
        gamma = real_channel_scores.clone().requires_grad_(True)

        # Compute structural benefit with proxy loss
        structural_benefit = compute_structural_benefit(
            gamma, A, proxy_loss, temperature=1.0
        )

        # Full saliency computation
        saliency = saliency_module.compute_saliency(
            model=real_resnet18,
            gamma=gamma,
            A=A,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=image,
            target=torch.tensor([label])
        )

        # Assertions
        assert saliency.shape == (n_channels,)
        assert torch.isfinite(saliency).all()
        assert saliency.std() > 0.01  # Meaningful variance
        assert structural_benefit.sum() > 0  # Some positive benefits

    def test_saliency_ranking_consistency(
        self, real_resnet18, sample_cifar100_batch
    ):
        """Test that saliency produces consistent channel rankings."""
        images, labels = sample_cifar100_batch
        first_image = images[:1]
        first_label = labels[:1]

        # Extract connections
        A = extract_consumer_connections(real_resnet18, first_image)

        # Create saliency module
        saliency_module = StructureAwareSaliency()

        # Compute saliency twice with same inputs
        gamma = torch.rand(A.shape[1], requires_grad=True)

        saliency1 = saliency_module.compute_saliency(
            model=real_resnet18,
            gamma=gamma,
            A=A,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=first_image,
            target=first_label
        )

        saliency2 = saliency_module.compute_saliency(
            model=real_resnet18,
            gamma=gamma,
            A=A,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=first_image,
            target=first_label
        )

        # Rankings should be identical
        rank1 = saliency1.argsort(descending=True)
        rank2 = saliency2.argsort(descending=True)
        assert torch.equal(rank1, rank2)

    def test_saliency_with_different_models(
        self, real_resnet18, real_mobilenet, single_cifar100_image
    ):
        """Test saliency computation with different architectures."""
        image, label = single_cifar100_image

        # Test with ResNet18
        A_resnet = extract_consumer_connections(real_resnet18, image)
        saliency_module = StructureAwareSaliency()
        gamma_resnet = torch.rand(A_resnet.shape[1], requires_grad=True)

        saliency_resnet = saliency_module.compute_saliency(
            model=real_resnet18,
            gamma=gamma_resnet,
            A=A_resnet,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=image,
            target=torch.tensor([label])
        )

        # Test with MobileNet
        A_mobilenet = extract_consumer_connections(real_mobilenet, image)
        gamma_mobilenet = torch.rand(A_mobilenet.shape[1], requires_grad=True)

        # For MobileNet, use the first conv in features
        first_conv = real_mobilenet.features[0][0]

        saliency_mobilenet = saliency_module.compute_saliency(
            model=real_mobilenet,
            gamma=gamma_mobilenet,
            A=A_mobilenet,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=image,
            target=torch.tensor([label]),
            layer=first_conv
        )

        # Both should produce valid saliencies
        assert torch.isfinite(saliency_resnet).all()
        assert torch.isfinite(saliency_mobilenet).all()
        assert saliency_resnet.shape[0] == A_resnet.shape[1]
        assert saliency_mobilenet.shape[0] == A_mobilenet.shape[1]

    def test_saliency_pruning_workflow(
        self, real_resnet18, single_cifar100_image
    ):
        """Test end-to-end pruning workflow with saliency."""
        image, label = single_cifar100_image

        # Step 1: Extract connections
        A = extract_consumer_connections(real_resnet18, image)
        n_channels = A.shape[1]

        # Step 2: Initialize gamma (all channels active)
        gamma = torch.ones(n_channels, requires_grad=True)

        # Step 3: Compute saliency
        saliency_module = StructureAwareSaliency()
        saliency = saliency_module.compute_saliency(
            model=real_resnet18,
            gamma=gamma,
            A=A,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=image,
            target=torch.tensor([label])
        )

        # Step 4: Rank channels by saliency
        sorted_indices = saliency.argsort(descending=False)  # Low to high

        # Step 5: Select channels to prune (bottom 30%)
        prune_ratio = 0.3
        num_prune = int(n_channels * prune_ratio)
        channels_to_prune = sorted_indices[:num_prune]

        # Step 6: Create pruning mask
        mask = torch.ones(n_channels)
        mask[channels_to_prune] = 0

        # Assertions
        assert mask.sum() == n_channels - num_prune
        assert (mask == 0).sum() == num_prune
        assert mask[sorted_indices[-1]] == 1  # Most important kept
        assert mask[sorted_indices[0]] == 0  # Least important pruned

    def test_metric_combination_effects(
        self, real_resnet18, single_cifar100_image
    ):
        """Test how different metric combinations affect saliency."""
        image, label = single_cifar100_image
        A = extract_consumer_connections(real_resnet18, image)
        gamma = torch.rand(A.shape[1], requires_grad=True)

        # Different weight configurations
        configs = [
            (1.0, 0.0, 0.0, 0.0, 0.0),  # Task only
            (0.0, 1.0, 0.0, 0.0, 0.0),  # Structure only
            (0.0, 0.0, 1.0, 0.0, 0.0),  # Degree only
            (0.0, 0.0, 0.0, 1.0, 0.0),  # Betweenness only
            (0.0, 0.0, 0.0, 0.0, 1.0),  # Sharing only
            (0.2, 0.2, 0.2, 0.2, 0.2),  # Balanced
        ]

        saliencies = []
        for weights in configs:
            module = StructureAwareSaliency(weights=weights)
            saliency = module.compute_saliency(
                model=real_resnet18,
                gamma=gamma,
                A=A,
                task_loss_fn=nn.CrossEntropyLoss(),
                sample_input=image,
                target=torch.tensor([label])
            )
            saliencies.append(saliency)

        # All should be different
        for i in range(len(saliencies)):
            for j in range(i + 1, len(saliencies)):
                assert not torch.allclose(saliencies[i], saliencies[j])

    def test_saliency_gradient_flow(
        self, real_resnet18, single_cifar100_image
    ):
        """Test that gradients flow through saliency computation."""
        image, label = single_cifar100_image
        A = extract_consumer_connections(real_resnet18, image)

        # Create gamma with gradient tracking
        gamma = torch.rand(A.shape[1], requires_grad=True)

        # Create proxy loss for structural benefit
        proxy_loss = ProxyLossModule(num_channels=A.shape[1])

        # Compute structural benefit (should be differentiable)
        structural_benefit = compute_structural_benefit(
            gamma, A, proxy_loss, temperature=1.0
        )

        # Check gradient flow
        if gamma.grad is not None:
            gamma.grad.zero_()

        # Compute proxy loss
        loss = proxy_loss(gamma, A, temperature=1.0)
        loss.backward()

        # Gradients should exist
        assert gamma.grad is not None
        assert not torch.all(gamma.grad == 0)

    def test_centrality_metrics_correctness(self):
        """Test centrality metrics on known graph structures."""
        # Create a star graph (one central node connects to all)
        # Channel 0 is the center
        A_star = torch.zeros(5, 3)
        A_star[0, 0] = 1  # Center node uses channel 0
        A_star[1, 0] = 1  # All others connect through channel 0
        A_star[1, 1] = 1  # But also use their own channels
        A_star[2, 0] = 1
        A_star[2, 2] = 1
        A_star[3, 0] = 1
        A_star[3, 1] = 1
        A_star[4, 0] = 1
        A_star[4, 2] = 1

        # Degree centrality
        degree = compute_degree_centrality(A_star)
        assert degree[0] > degree[1]  # Center has highest degree
        assert degree[0] > degree[2]

        # Betweenness centrality
        betweenness = compute_betweenness_centrality(A_star)
        assert betweenness[0] >= betweenness[1]  # Center has high betweenness
        assert betweenness[0] >= betweenness[2]

        # Sharing quality (variance)
        sharing = compute_sharing_quality(A_star)
        # All channels have some variance in usage
        assert (sharing >= 0).all()

    def test_batch_processing(
        self, real_resnet18, sample_cifar100_batch
    ):
        """Test saliency computation with batch processing."""
        images, labels = sample_cifar100_batch

        # Process each image in batch
        saliencies = []
        for i in range(images.shape[0]):
            single_image = images[i:i+1]
            single_label = labels[i:i+1]

            A = extract_consumer_connections(real_resnet18, single_image)
            gamma = torch.rand(A.shape[1], requires_grad=True)

            module = StructureAwareSaliency()
            saliency = module.compute_saliency(
                model=real_resnet18,
                gamma=gamma,
                A=A,
                task_loss_fn=nn.CrossEntropyLoss(),
                sample_input=single_image,
                target=single_label
            )
            saliencies.append(saliency)

        # All should have same shape but different values
        for i in range(len(saliencies)):
            assert saliencies[i].shape == saliencies[0].shape
            if i > 0:
                # Different images should produce different saliencies
                assert not torch.allclose(saliencies[i], saliencies[0])