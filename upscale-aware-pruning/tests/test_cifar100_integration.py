"""
Integration tests for CIFAR-100 dataset usage.

Ensures CIFAR-100 is correctly loaded and used throughout the project.
NO mock data - only real CIFAR-100 data!
"""

import pytest
import torch
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from upscale_aware import constants
from upscale_aware.utils import extract_consumer_connections, get_upscale_trace
from upscale_aware.proxy_loss import ProxyLossModule


class TestCIFAR100Integration:
    """Test CIFAR-100 dataset integration."""

    def test_cifar100_dataset_loaded(self, cifar100_dataset):
        """Test that CIFAR-100 dataset is properly loaded."""
        assert cifar100_dataset is not None
        assert len(cifar100_dataset) == 10000  # CIFAR-100 test set size
        # CIFAR-100 has 100 classes (not 10 like CIFAR-10)
        assert len(cifar100_dataset.classes) == 100

    def test_cifar100_batch_shape(self, sample_cifar100_batch):
        """Test CIFAR-100 batch has correct shape."""
        images, labels = sample_cifar100_batch
        assert images.shape[0] == 4  # Batch size
        assert images.shape[1] == 3  # RGB channels
        assert images.shape[2] == 224  # Height (resized)
        assert images.shape[3] == 224  # Width (resized)

        # Labels should be in range [0, 99] for CIFAR-100
        assert labels.min() >= 0
        assert labels.max() < 100

    def test_cifar100_single_image(self, single_cifar100_image):
        """Test single CIFAR-100 image."""
        image, label = single_cifar100_image
        assert image.shape == (1, 3, 224, 224)
        assert 0 <= label < 100  # CIFAR-100 has 100 classes

    def test_proxy_loss_with_cifar100(
        self, real_resnet18, single_cifar100_image, real_channel_scores
    ):
        """Test proxy loss computation with CIFAR-100 data."""
        image, _ = single_cifar100_image

        # Get trace using CIFAR-100
        trace = get_upscale_trace(real_resnet18, image)
        assert 'consumers' in trace

        # Extract connections
        A = extract_consumer_connections(real_resnet18, image)
        assert isinstance(A, torch.Tensor)

        # Compute proxy loss
        module = ProxyLossModule(num_channels=64)
        loss = module(real_channel_scores, A)

        assert torch.isfinite(loss)
        assert loss < 0  # Negative for minimization

    def test_backward_compatibility_aliases(
        self, cifar10_dataset, cifar10_loader, single_cifar10_image
    ):
        """Test that backward compatibility aliases work (but use CIFAR-100)."""
        # These should actually return CIFAR-100 data
        assert len(cifar10_dataset.classes) == 100  # CIFAR-100!

        # Loader should also use CIFAR-100
        images, labels = next(iter(cifar10_loader))
        assert labels.max() >= 10  # Would be impossible with CIFAR-10

        # Single image alias
        image, label = single_cifar10_image
        assert image.shape == (1, 3, 224, 224)

    def test_constants_cifar100_dir(self):
        """Test that CIFAR100_DIR constant is properly defined."""
        assert hasattr(constants, 'CIFAR100_DIR')
        assert isinstance(constants.CIFAR100_DIR, Path)
        assert constants.CIFAR100_DIR.exists()
        assert 'cifar100' in str(constants.CIFAR100_DIR)

    def test_upscale_trace_with_batch(self, real_resnet18, sample_cifar100_batch):
        """Test UPSCALE trace with CIFAR-100 batch."""
        images, _ = sample_cifar100_batch

        # Should handle batch properly
        trace = get_upscale_trace(real_resnet18, images)
        assert isinstance(trace, dict)
        assert 'consumers' in trace