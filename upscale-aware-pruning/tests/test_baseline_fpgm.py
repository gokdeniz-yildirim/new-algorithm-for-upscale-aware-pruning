#!/usr/bin/env python3
"""
Tests for FPGM (Filter Pruning via Geometric Median) baseline implementation.
"""

import pytest
import torch
import torch.nn as nn
import torchvision.models as models
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestFPGMBaseline:
    """Test FPGM baseline implementation."""

    def test_fpgm_geometric_median(self):
        """Test FPGM geometric median computation."""
        from src.baselines.fpgm import FPGMPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        layer = model.conv1

        pruner = FPGMPruning(model, pruning_ratio=0.5)

        # Compute geometric median distances
        distances = pruner.compute_geometric_median_distance(layer)

        # Check shape
        assert distances.shape == (layer.out_channels,)

        # Check all non-negative (distances)
        assert (distances >= 0).all()

        # Verify distance computation
        weights = layer.weight.view(layer.out_channels, -1)
        pairwise_distances = torch.cdist(weights, weights, p=2)
        expected = pairwise_distances.sum(dim=1)
        assert torch.allclose(distances, expected, rtol=1e-5)

    def test_fpgm_channel_selection(self):
        """Test FPGM channel selection (prune filters close to geometric median)."""
        from src.baselines.fpgm import FPGMPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        layer = model.conv1

        pruner = FPGMPruning(model, pruning_ratio=0.5)

        # Get channels to prune (closest to geometric median)
        channels_to_prune = pruner.select_channels_to_prune(layer, ratio=0.5)

        # Check correct number
        expected_pruned = int(layer.out_channels * 0.5)
        assert len(channels_to_prune) == expected_pruned

        # Check that channels with smallest distances are selected
        distances = pruner.compute_geometric_median_distance(layer)
        _, closest_indices = torch.topk(distances, expected_pruned, largest=False)
        assert set(channels_to_prune.tolist()) == set(closest_indices.tolist())

    def test_fpgm_vs_magnitude(self):
        """Test that FPGM differs from magnitude pruning."""
        from src.baselines.fpgm import FPGMPruning
        from src.baselines.lamp import LAMPPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        layer = model.conv1

        # Get FPGM channels
        fpgm_pruner = FPGMPruning(model, pruning_ratio=0.5)
        fpgm_channels = fpgm_pruner.select_channels_to_prune(layer, ratio=0.5)

        # Get magnitude-based channels
        lamp_pruner = LAMPPruning(model, pruning_ratio=0.5)
        lamp_channels = lamp_pruner.select_channels_to_prune(layer, ratio=0.5)

        # They should generally be different
        # (might overlap but not identical)
        overlap = set(fpgm_channels.tolist()) & set(lamp_channels.tolist())
        assert len(overlap) < len(fpgm_channels)  # Not completely the same

    def test_fpgm_pruning_application(self):
        """Test applying FPGM pruning."""
        from src.baselines.fpgm import FPGMPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        original_params = sum(p.numel() for p in model.parameters())

        pruner = FPGMPruning(model, pruning_ratio=0.5)

        # Apply pruning
        pruned_model = pruner.prune()

        # Test forward pass
        x = torch.randn(1, 3, 224, 224, device=device)
        y = pruned_model(x)
        assert y.shape == (1, 1000)

        # Parameters should be reduced
        new_params = sum(p.numel() for p in pruned_model.parameters())
        assert new_params <= original_params

    def test_fpgm_multiple_layers(self):
        """Test FPGM on multiple layers."""
        from src.baselines.fpgm import FPGMPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)

        pruner = FPGMPruning(model, pruning_ratio=0.3)

        # Apply to multiple conv layers
        for name, module in model.named_modules():
            if isinstance(module, nn.Conv2d):
                channels = pruner.select_channels_to_prune(module, ratio=0.3)
                expected = int(module.out_channels * 0.3)
                assert len(channels) == expected


if __name__ == "__main__":
    pytest.main([__file__, "-v"])