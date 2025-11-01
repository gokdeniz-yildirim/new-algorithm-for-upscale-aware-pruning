"""
Edge case tests for saliency module to boost coverage.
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
)
from upscale_aware.utils import extract_consumer_connections


class TestSaliencyEdgeCases:
    """Test edge cases in saliency computation."""

    def test_task_importance_no_gradients(self, real_resnet18, single_cifar100_image):
        """Test task importance when gradients are None."""
        image, label = single_cifar100_image

        # Get first conv layer and disable gradients
        first_conv = real_resnet18.conv1
        first_conv.weight.requires_grad_(False)

        # This should handle the fallback case
        task_importance = compute_task_importance(
            model=real_resnet18,
            layer=first_conv,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=image,
            target=torch.tensor([label])
        )

        # Should return zeros when no gradients
        assert task_importance.shape == (first_conv.out_channels,)
        # Re-enable gradients for other tests
        first_conv.weight.requires_grad_(True)

    def test_structural_benefit_simplified_path(self, real_resnet18, single_cifar100_image):
        """Test structural benefit without proxy loss module."""
        image, _ = single_cifar100_image
        real_consumer_connections = extract_consumer_connections(real_resnet18, image)
        n_channels = real_consumer_connections.shape[1]
        gamma = torch.rand(n_channels, requires_grad=True)

        # Call without proxy_loss_module to test simplified path
        structural_benefit = compute_structural_benefit(
            gamma=gamma,
            A=real_consumer_connections,
            proxy_loss_module=None,  # Force simplified path
            temperature=1.0
        )

        # Should use degree as proxy
        assert structural_benefit.shape == (n_channels,)
        assert (structural_benefit >= 0).all()
        assert structural_benefit.sum() > 0

    def test_task_importance_with_linear_layer(self, real_resnet18, single_cifar100_image):
        """Test task importance with a linear layer."""
        image, label = single_cifar100_image

        # Get the final FC layer
        fc_layer = real_resnet18.fc
        fc_layer.weight.requires_grad_(True)

        # Forward pass to get features at FC layer
        # First we need to get features before FC
        with torch.no_grad():
            x = real_resnet18.conv1(image)
            x = real_resnet18.bn1(x)
            x = real_resnet18.relu(x)
            x = real_resnet18.maxpool(x)
            x = real_resnet18.layer1(x)
            x = real_resnet18.layer2(x)
            x = real_resnet18.layer3(x)
            x = real_resnet18.layer4(x)
            x = real_resnet18.avgpool(x)
            features = torch.flatten(x, 1)

        # Now compute task importance for FC layer
        # Create a simple model wrapper for FC layer
        class FCWrapper(nn.Module):
            def __init__(self, fc):
                super().__init__()
                self.fc = fc

            def forward(self, x):
                return self.fc(x)

        wrapper = FCWrapper(fc_layer)

        task_importance = compute_task_importance(
            model=wrapper,
            layer=fc_layer,
            task_loss_fn=nn.CrossEntropyLoss(),
            sample_input=features,
            target=torch.tensor([label])
        )

        # Should handle linear layers (out_features instead of out_channels)
        assert task_importance.shape == (fc_layer.out_features,)
        assert (task_importance >= 0).all()  # Gradient norms are non-negative