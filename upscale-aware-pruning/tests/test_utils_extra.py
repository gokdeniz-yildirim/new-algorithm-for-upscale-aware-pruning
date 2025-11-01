"""
Additional tests for utils module to increase coverage.
"""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from upscale_aware.utils import (
    extract_consumer_connections,
    get_upscale_trace,
    _get_layer_channels,
    _fallback_trace,
    _create_mock_consumers
)


class TestUtilsExtra:
    """Additional tests for utils module."""

    def test_extract_with_invalid_layer_name(self, real_resnet18, single_cifar10_image):
        """Test extraction with non-existent layer name."""
        image, _ = single_cifar10_image

        # Should use fallback for non-existent layer
        A = extract_consumer_connections(
            real_resnet18, image,
            layer_name='nonexistent_layer'
        )
        assert isinstance(A, torch.Tensor)

    def test_get_upscale_trace_fallback(self, real_resnet18, single_cifar10_image):
        """Test that fallback trace works."""
        image, _ = single_cifar10_image

        # Since UPSCALE is not installed, this should use fallback
        trace = get_upscale_trace(real_resnet18, image)

        assert isinstance(trace, dict)
        assert 'consumers' in trace
        assert 'dependencies' in trace

    def test_fallback_trace_directly(self, real_resnet18, single_cifar10_image):
        """Test _fallback_trace function directly."""
        image, _ = single_cifar10_image

        trace = _fallback_trace(real_resnet18, image)

        assert isinstance(trace, dict)
        assert 'consumers' in trace
        assert len(trace['consumers']) > 0
        assert 'dependencies' in trace

    def test_create_mock_consumers(self, real_resnet18):
        """Test _create_mock_consumers function."""
        consumers = _create_mock_consumers(real_resnet18)

        assert isinstance(consumers, list)
        assert len(consumers) == 50  # Default number of nodes

        for consumer in consumers:
            assert 'node_id' in consumer
            assert 'channel_indices' in consumer
            assert isinstance(consumer['channel_indices'], list)

    def test_get_layer_channels_linear(self):
        """Test _get_layer_channels with Linear layer."""
        model = nn.Sequential(
            nn.Conv2d(3, 64, 3),
            nn.Flatten(),
            nn.Linear(64 * 30 * 30, 100)
        )

        # Get channels for linear layer
        channels = _get_layer_channels(model, '2')
        assert channels == 100

    def test_get_layer_channels_unknown_type(self):
        """Test _get_layer_channels with unknown layer type."""
        model = nn.Sequential(
            nn.Conv2d(3, 64, 3),
            nn.ReLU(),  # Not Conv2d or Linear
            nn.MaxPool2d(2)
        )

        # Should return default for ReLU
        channels = _get_layer_channels(model, '1')
        assert channels == 64  # Default value

    def test_get_layer_channels_nested_access(self, real_resnet18):
        """Test _get_layer_channels with nested layer access."""
        # Access layer1.0.conv2
        channels = _get_layer_channels(real_resnet18, 'layer1.0.conv2')
        assert channels == 64

        # Access layer2.0.conv1
        channels = _get_layer_channels(real_resnet18, 'layer2.0.conv1')
        assert channels == 128

    def test_extract_with_layer2(self, real_resnet18, single_cifar10_image):
        """Test extracting connections from layer2."""
        image, _ = single_cifar10_image

        A = extract_consumer_connections(
            real_resnet18, image,
            layer_name='layer2.0.conv1'
        )
        assert A.shape[1] == 128  # Layer2 has 128 channels

    def test_get_layer_channels_fallback(self):
        """Test _get_layer_channels fallback for unknown model."""
        model = nn.Module()  # Empty model

        # Should return fallback value
        channels = _get_layer_channels(model, 'conv1')
        assert channels == 32  # Fallback value for conv1 without the layer

    def test_get_trace_with_batch_more_than_one(self, real_resnet18, sample_cifar10_batch):
        """Test get_upscale_trace with batch size > 1."""
        images, _ = sample_cifar10_batch
        assert images.shape[0] == 4  # Batch of 4

        # Should handle batch properly
        trace = get_upscale_trace(real_resnet18, images)

        assert isinstance(trace, dict)
        assert 'consumers' in trace
        assert 'dependencies' in trace