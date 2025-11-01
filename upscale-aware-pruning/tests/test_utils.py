"""
Tests for upscale_aware.utils module.

Tests consumer connection extraction and adjacency matrix creation
using real models and data. NO MOCKS.
"""

import pytest
import torch
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# These imports will fail initially (RED phase of TDD)
from upscale_aware.utils import (
    extract_consumer_connections,
    create_adjacency_matrix,
    get_upscale_trace,
    parse_consumers_to_matrix,
    validate_connection_matrix
)


class TestExtractConsumerConnections:
    """Test consumer connection extraction from UPSCALE traces."""

    def test_extract_consumer_connections_exists(self):
        """Test that extract_consumer_connections function exists."""
        assert callable(extract_consumer_connections)

    def test_extract_from_resnet18(self, real_resnet18, single_cifar10_image):
        """
        Test extracting consumer connections from real ResNet18.

        Args:
            real_resnet18: Pretrained ResNet18 model
            single_cifar10_image: Real CIFAR-10 image
        """
        image, _ = single_cifar10_image

        # Extract connections
        A = extract_consumer_connections(real_resnet18, image)

        # Validate output
        assert isinstance(A, torch.Tensor)
        assert A.dtype == torch.float32
        assert len(A.shape) == 2  # Should be 2D matrix
        assert A.shape[1] == 64  # ResNet18 first conv has 64 channels

        # Connection matrix should be binary
        unique_values = torch.unique(A)
        assert torch.all((unique_values == 0) | (unique_values == 1))

        # Should have at least some connections
        assert A.sum() > 0

    def test_extract_from_mobilenet(self, real_mobilenet, single_cifar10_image):
        """
        Test extracting connections from MobileNetV2.

        Args:
            real_mobilenet: Pretrained MobileNetV2 model
            single_cifar10_image: Real CIFAR-10 image
        """
        image, _ = single_cifar10_image

        A = extract_consumer_connections(real_mobilenet, image)

        assert isinstance(A, torch.Tensor)
        assert A.dtype == torch.float32
        assert len(A.shape) == 2
        # MobileNetV2 first conv has 32 channels
        assert A.shape[1] == 32

    def test_extract_with_batch(self, real_resnet18, sample_cifar10_batch):
        """
        Test extraction with batch of images.

        Args:
            real_resnet18: Pretrained ResNet18 model
            sample_cifar10_batch: Batch of real CIFAR-10 images
        """
        images, _ = sample_cifar10_batch

        # Should handle batch properly (use first image)
        A = extract_consumer_connections(real_resnet18, images)

        assert isinstance(A, torch.Tensor)
        assert A.shape[1] == 64

    def test_extract_specific_layer(self, real_resnet18, single_cifar10_image):
        """
        Test extracting connections for specific layer.

        Args:
            real_resnet18: Pretrained ResNet18 model
            single_cifar10_image: Real CIFAR-10 image
        """
        image, _ = single_cifar10_image

        # Extract for specific layer
        A = extract_consumer_connections(
            real_resnet18,
            image,
            layer_name='conv1'
        )

        assert isinstance(A, torch.Tensor)
        assert A.shape[1] == 64  # conv1 has 64 channels

        # Try different layer
        A_layer2 = extract_consumer_connections(
            real_resnet18,
            image,
            layer_name='layer1.0.conv1'
        )

        assert A_layer2.shape[1] == 64  # First conv in layer1

    def test_extract_validates_input(self, real_resnet18):
        """
        Test input validation.

        Args:
            real_resnet18: Pretrained ResNet18 model
        """
        # Invalid input shape
        invalid_input = torch.zeros(2, 2)  # Wrong shape

        with pytest.raises(ValueError, match="Invalid input shape"):
            extract_consumer_connections(real_resnet18, invalid_input)

        # None input
        with pytest.raises(ValueError, match="Input cannot be None"):
            extract_consumer_connections(real_resnet18, None)


class TestGetUPSCALETrace:
    """Test UPSCALE trace generation."""

    def test_get_upscale_trace_exists(self):
        """Test that get_upscale_trace function exists."""
        assert callable(get_upscale_trace)

    def test_get_trace_from_resnet(self, real_resnet18, single_cifar10_image):
        """
        Test getting UPSCALE trace from ResNet18.

        Args:
            real_resnet18: Pretrained ResNet18 model
            single_cifar10_image: Real CIFAR-10 image
        """
        image, _ = single_cifar10_image

        trace = get_upscale_trace(real_resnet18, image)

        assert trace is not None
        assert 'consumers' in trace
        assert 'dependencies' in trace
        assert len(trace['consumers']) > 0

    def test_trace_contains_channel_info(self, real_resnet18, single_cifar10_image):
        """
        Test that trace contains channel information.

        Args:
            real_resnet18: Pretrained ResNet18 model
            single_cifar10_image: Real CIFAR-10 image
        """
        image, _ = single_cifar10_image

        trace = get_upscale_trace(real_resnet18, image)

        # Should have channel indices
        for consumer in trace['consumers']:
            assert 'channel_indices' in consumer
            assert isinstance(consumer['channel_indices'], list)
            assert len(consumer['channel_indices']) > 0


class TestParseConsumersToMatrix:
    """Test parsing consumer information to connection matrix."""

    def test_parse_consumers_exists(self):
        """Test that parse_consumers_to_matrix function exists."""
        assert callable(parse_consumers_to_matrix)

    def test_parse_simple_consumers(self):
        """Test parsing simple consumer structure."""
        # Create mock consumer structure (based on UPSCALE format)
        consumers = [
            {'node_id': 0, 'channel_indices': [0, 1, 2]},
            {'node_id': 1, 'channel_indices': [1, 3]},
            {'node_id': 2, 'channel_indices': [0, 2, 3]},
        ]

        A = parse_consumers_to_matrix(consumers, num_channels=4)

        assert isinstance(A, torch.Tensor)
        assert A.shape == (3, 4)  # 3 nodes, 4 channels

        # Check specific connections
        assert A[0, 0] == 1  # Node 0 uses channel 0
        assert A[0, 1] == 1  # Node 0 uses channel 1
        assert A[0, 2] == 1  # Node 0 uses channel 2
        assert A[0, 3] == 0  # Node 0 doesn't use channel 3

        assert A[1, 0] == 0  # Node 1 doesn't use channel 0
        assert A[1, 1] == 1  # Node 1 uses channel 1

    def test_parse_empty_consumers(self):
        """Test parsing empty consumer list."""
        consumers = []

        A = parse_consumers_to_matrix(consumers, num_channels=64)

        assert isinstance(A, torch.Tensor)
        assert A.shape == (0, 64)  # No nodes, 64 channels

    def test_parse_large_consumer_set(self, consumer_matrix_shape):
        """
        Test parsing large consumer set.

        Args:
            consumer_matrix_shape: Expected matrix shape
        """
        num_nodes, num_channels = consumer_matrix_shape

        # Create realistic consumer structure
        consumers = []
        for node_id in range(num_nodes):
            # Each node uses random subset of channels
            # (but deterministic for testing)
            channels = list(range(node_id % num_channels,
                                 min(num_channels, node_id % num_channels + 10)))
            consumers.append({
                'node_id': node_id,
                'channel_indices': channels
            })

        A = parse_consumers_to_matrix(consumers, num_channels=num_channels)

        assert A.shape == (num_nodes, num_channels)
        assert A.min() == 0
        assert A.max() == 1


class TestCreateAdjacencyMatrix:
    """Test adjacency matrix creation from connection matrix."""

    def test_create_adjacency_matrix_exists(self):
        """Test that create_adjacency_matrix function exists."""
        assert callable(create_adjacency_matrix)

    def test_create_simple_adjacency(self):
        """Test creating adjacency matrix from simple connections."""
        # Create simple connection matrix
        A = torch.tensor([
            [1, 1, 0],  # Node 0 uses channels 0, 1
            [0, 1, 1],  # Node 1 uses channels 1, 2
            [1, 0, 1],  # Node 2 uses channels 0, 2
        ], dtype=torch.float32)

        adj = create_adjacency_matrix(A)

        assert isinstance(adj, torch.Tensor)
        assert adj.shape == (3, 3)  # Node-to-node adjacency

        # Nodes 0 and 1 share channel 1
        assert adj[0, 1] > 0
        assert adj[1, 0] > 0  # Should be symmetric

        # Nodes 0 and 2 share channel 0
        assert adj[0, 2] > 0
        assert adj[2, 0] > 0

        # Nodes 1 and 2 share channel 2
        assert adj[1, 2] > 0
        assert adj[2, 1] > 0

    def test_adjacency_is_symmetric(self):
        """Test that adjacency matrix is symmetric."""
        # Random but deterministic connection matrix
        torch.manual_seed(42)
        A = (torch.rand(10, 20) > 0.7).float()

        adj = create_adjacency_matrix(A)

        # Check symmetry
        assert torch.allclose(adj, adj.t())

    def test_adjacency_diagonal_zero(self):
        """Test that adjacency matrix has zero diagonal."""
        A = torch.ones(5, 10)  # All nodes use all channels

        adj = create_adjacency_matrix(A)

        # Diagonal should be zero (no self-loops)
        assert torch.all(torch.diag(adj) == 0)


class TestValidateConnectionMatrix:
    """Test connection matrix validation."""

    def test_validate_connection_matrix_exists(self):
        """Test that validate_connection_matrix function exists."""
        assert callable(validate_connection_matrix)

    def test_validate_valid_matrix(self):
        """Test validation of valid connection matrix."""
        A = torch.tensor([
            [1, 0, 1],
            [0, 1, 1],
        ], dtype=torch.float32)

        # Should not raise
        validate_connection_matrix(A)

    def test_validate_invalid_values(self):
        """Test validation catches non-binary values."""
        A = torch.tensor([
            [0.5, 0, 1],  # 0.5 is invalid
            [0, 1, 1],
        ])

        with pytest.raises(ValueError, match="binary"):
            validate_connection_matrix(A)

    def test_validate_wrong_dimensions(self):
        """Test validation catches wrong dimensions."""
        # 1D tensor
        A = torch.tensor([1, 0, 1])

        with pytest.raises(ValueError, match="2D"):
            validate_connection_matrix(A)

        # 3D tensor
        A = torch.ones(2, 3, 4)

        with pytest.raises(ValueError, match="2D"):
            validate_connection_matrix(A)

    def test_validate_empty_matrix(self):
        """Test validation of empty matrix."""
        A = torch.empty(0, 64)

        # Empty is valid (no nodes)
        validate_connection_matrix(A)

        A = torch.empty(10, 0)

        # No channels is invalid
        with pytest.raises(ValueError, match="channel"):
            validate_connection_matrix(A)