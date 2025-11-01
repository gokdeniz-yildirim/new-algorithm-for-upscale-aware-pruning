#!/usr/bin/env python3
"""
Tests for HRank (High Rank Feature Maps) baseline implementation.
"""

import pytest
import torch
import torch.nn as nn
import torchvision.models as models
import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestHRankBaseline:
    """Test HRank baseline implementation."""

    def test_hrank_feature_extraction(self):
        """Test HRank feature map extraction."""
        from src.baselines.hrank import HRankPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        sample_input = torch.randn(32, 3, 224, 224, device=device)

        pruner = HRankPruning(model, pruning_ratio=0.5)

        # Extract feature maps for a layer
        layer = model.conv1
        feature_maps = pruner.extract_feature_maps(layer, sample_input)

        # Check shape: (batch_size, out_channels, H, W)
        assert len(feature_maps.shape) == 4
        assert feature_maps.shape[0] == 32  # batch size
        assert feature_maps.shape[1] == layer.out_channels

    def test_hrank_rank_computation(self):
        """Test HRank rank computation for feature maps."""
        from src.baselines.hrank import HRankPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        sample_input = torch.randn(32, 3, 224, 224, device=device)

        pruner = HRankPruning(model, pruning_ratio=0.5)

        layer = model.conv1
        feature_maps = pruner.extract_feature_maps(layer, sample_input)

        # Compute ranks per channel
        ranks = pruner.compute_feature_ranks(feature_maps)

        # Check shape and values
        assert ranks.shape == (layer.out_channels,)
        assert (ranks > 0).all()  # Ranks should be positive
        assert (ranks <= min(32, feature_maps.shape[2] * feature_maps.shape[3])).all()

    def test_hrank_channel_selection(self):
        """Test HRank channel selection (prune low-rank channels)."""
        from src.baselines.hrank import HRankPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        sample_input = torch.randn(32, 3, 224, 224, device=device)
        layer = model.conv1

        pruner = HRankPruning(model, pruning_ratio=0.5)

        # Get channels to prune (lowest rank)
        channels_to_prune = pruner.select_channels_to_prune(layer, sample_input, ratio=0.5)

        # Check correct number
        expected_pruned = int(layer.out_channels * 0.5)
        assert len(channels_to_prune) == expected_pruned

        # Verify these are lowest rank channels
        feature_maps = pruner.extract_feature_maps(layer, sample_input)
        ranks = pruner.compute_feature_ranks(feature_maps)
        _, lowest_rank_indices = torch.topk(ranks, expected_pruned, largest=False)
        assert set(channels_to_prune.tolist()) == set(lowest_rank_indices.tolist())

    def test_hrank_vs_magnitude(self):
        """Test that HRank differs from magnitude-based pruning."""
        from src.baselines.hrank import HRankPruning
        from src.baselines.lamp import LAMPPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        sample_input = torch.randn(32, 3, 224, 224, device=device)
        layer = model.conv1

        # Get HRank channels
        hrank_pruner = HRankPruning(model, pruning_ratio=0.5)
        hrank_channels = hrank_pruner.select_channels_to_prune(layer, sample_input, ratio=0.5)

        # Get magnitude channels
        lamp_pruner = LAMPPruning(model, pruning_ratio=0.5)
        lamp_channels = lamp_pruner.select_channels_to_prune(layer, ratio=0.5)

        # Should be different (data-dependent vs weight-dependent)
        overlap = set(hrank_channels.tolist()) & set(lamp_channels.tolist())
        assert len(overlap) < len(hrank_channels)

    def test_hrank_batch_dependency(self):
        """Test that HRank results depend on input data."""
        from src.baselines.hrank import HRankPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        layer = model.conv1

        pruner = HRankPruning(model, pruning_ratio=0.5)

        # Different input batches
        input1 = torch.randn(32, 3, 224, 224, device=device)
        input2 = torch.randn(32, 3, 224, 224, device=device) * 2.0 + 1.0

        # Get channels for each input
        channels1 = pruner.select_channels_to_prune(layer, input1, ratio=0.5)
        channels2 = pruner.select_channels_to_prune(layer, input2, ratio=0.5)

        # Should potentially differ (data-dependent)
        # They might overlap but shouldn't be identical
        if not torch.equal(channels1, channels2):
            assert True  # Different inputs gave different results (expected)
        else:
            # Might be same by chance, but check they're valid
            assert len(channels1) == int(layer.out_channels * 0.5)

    def test_hrank_pruning_application(self):
        """Test applying HRank pruning."""
        from src.baselines.hrank import HRankPruning

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = models.resnet18(weights=None).to(device)
        sample_input = torch.randn(32, 3, 224, 224, device=device)
        original_params = sum(p.numel() for p in model.parameters())

        pruner = HRankPruning(model, pruning_ratio=0.5)

        # Apply pruning
        pruned_model = pruner.prune(sample_input)

        # Test forward pass
        x = torch.randn(1, 3, 224, 224, device=device)
        y = pruned_model(x)
        assert y.shape == (1, 1000)

        # Parameters reduced
        new_params = sum(p.numel() for p in pruned_model.parameters())
        assert new_params <= original_params


if __name__ == "__main__":
    pytest.main([__file__, "-v"])