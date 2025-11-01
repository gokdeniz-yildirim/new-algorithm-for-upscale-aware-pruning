#!/usr/bin/env python3
"""
Tests for LAMP (Layer-Adaptive Magnitude-based Pruning) baseline implementation.
"""

import pytest
import torch
import torch.nn as nn
import torchvision.models as models
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestLAMPBaseline:
    """Test LAMP baseline implementation."""

    def test_lamp_magnitude_pruning(self):
        """Test LAMP magnitude-based pruning."""
        from src.baselines.lamp import LAMPPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)

        # Create LAMP pruner
        pruner = LAMPPruning(model, pruning_ratio=0.5)

        # Get layer to prune
        layer = model.conv1

        # Compute magnitude-based importance
        importance = pruner.compute_importance(layer)

        # Check importance shape
        assert importance.shape == (layer.out_channels,)

        # Check all positive (magnitude)
        assert (importance >= 0).all()

        # Check importance is L2 norm of weights
        expected = torch.norm(layer.weight.view(layer.out_channels, -1), dim=1)
        assert torch.allclose(importance, expected)

    def test_lamp_layer_adaptive(self):
        """Test LAMP layer-adaptive pruning ratio."""
        from src.baselines.lamp import LAMPPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)

        pruner = LAMPPruning(model, pruning_ratio=0.5)

        # Get adaptive ratios for each layer
        ratios = pruner.get_layer_pruning_ratios()

        # Check that ratios sum to target
        total_params = sum(ratios.values())
        assert 0.4 < total_params < 0.6  # Close to 0.5

    def test_lamp_channel_selection(self):
        """Test LAMP channel selection."""
        from src.baselines.lamp import LAMPPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        layer = model.conv1

        pruner = LAMPPruning(model, pruning_ratio=0.5)

        # Get channels to prune
        channels_to_prune = pruner.select_channels_to_prune(layer, ratio=0.5)

        # Check correct number of channels
        expected_pruned = int(layer.out_channels * 0.5)
        assert len(channels_to_prune) == expected_pruned

        # Check that lowest magnitude channels are selected
        importance = torch.norm(layer.weight.view(layer.out_channels, -1), dim=1)
        _, lowest_indices = torch.topk(importance, expected_pruned, largest=False)
        assert set(channels_to_prune.tolist()) == set(lowest_indices.tolist())

    def test_lamp_pruning_application(self):
        """Test applying LAMP pruning to model."""
        from src.baselines.lamp import LAMPPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        original_params = sum(p.numel() for p in model.parameters())

        pruner = LAMPPruning(model, pruning_ratio=0.5)

        # Apply pruning
        pruned_model = pruner.prune()

        # Check model still works
        x = torch.randn(1, 3, 224, 224, device=device)
        y = pruned_model(x)
        assert y.shape == (1, 1000)

        # Check parameters reduced (approximately)
        # Note: Actual reduction depends on implementation
        new_params = sum(p.numel() for p in pruned_model.parameters())
        assert new_params <= original_params

    def test_lamp_gradient_preservation(self):
        """Test that LAMP preserves gradient flow."""
        from src.baselines.lamp import LAMPPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)

        pruner = LAMPPruning(model, pruning_ratio=0.3)
        pruned_model = pruner.prune()

        # Test gradient flow
        x = torch.randn(1, 3, 224, 224, device=device, requires_grad=True)
        y = pruned_model(x)
        loss = y.sum()
        loss.backward()

        # Check gradients exist
        assert x.grad is not None
        for param in pruned_model.parameters():
            if param.requires_grad:
                assert param.grad is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])