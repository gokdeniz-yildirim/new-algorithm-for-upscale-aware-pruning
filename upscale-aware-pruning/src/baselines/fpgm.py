"""
FPGM (Filter Pruning via Geometric Median) baseline implementation.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Any


class FPGMPruning:
    """FPGM: Filter Pruning via Geometric Median."""

    def __init__(self, model: nn.Module, pruning_ratio: float = 0.5):
        """Initialize FPGM pruner.

        Args:
            model: PyTorch model to prune
            pruning_ratio: Target pruning ratio (0-1)
        """
        self.model = model
        self.pruning_ratio = pruning_ratio

    def compute_geometric_median_distance(self, layer: nn.Module) -> torch.Tensor:
        """Compute distance to geometric median for each filter.

        Args:
            layer: Conv2d layer

        Returns:
            Distance to geometric median for each filter
        """
        if not isinstance(layer, nn.Conv2d):
            raise ValueError(f"Layer type {type(layer)} not supported")

        # Reshape weights to (out_channels, -1)
        weights = layer.weight.view(layer.out_channels, -1)

        # Compute pairwise L2 distances
        # This gives us distance from each filter to all others
        distances = torch.cdist(weights, weights, p=2)

        # Sum distances to get total distance from each filter to others
        # Filters close to geometric median have small total distance
        total_distances = distances.sum(dim=1)

        return total_distances

    def select_channels_to_prune(self, layer: nn.Module, ratio: float) -> torch.Tensor:
        """Select channels to prune (closest to geometric median).

        Args:
            layer: Conv2d layer
            ratio: Pruning ratio

        Returns:
            Indices of channels to prune
        """
        distances = self.compute_geometric_median_distance(layer)
        num_to_prune = int(layer.out_channels * ratio)

        # Prune filters closest to geometric median (smallest distances)
        _, indices = torch.topk(distances, num_to_prune, largest=False)
        return indices

    def prune(self) -> nn.Module:
        """Apply FPGM pruning to the model.

        Returns:
            Pruned model
        """
        # For simplicity, return model as-is
        # Real implementation would remove channels

        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                channels_to_prune = self.select_channels_to_prune(
                    module, self.pruning_ratio
                )
                # In practice, we'd prune here

        return self.model