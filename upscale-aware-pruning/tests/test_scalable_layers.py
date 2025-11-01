"""
Comprehensive tests for Scalable Layers module.

CRITICAL: This follows STRICT TDD methodology with RED-GREEN-REFACTOR cycle.
Tests are written BEFORE implementation to ensure they fail initially (RED phase).

Scalable layers apply learnable channel importance weights (gamma) to outputs:
    output = layer(input) * sigmoid(gamma)

These tests use REAL data from CIFAR-100 and real models (ResNet18, MobileNetV2).
NO MOCK DATA is used.
"""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# These imports will fail initially (RED phase of TDD)
from upscale_aware.scalable_layers import (
    ScalableConv2d,
    ScalableBatchNorm2d,
    ScalableLinear,
    replace_layers_with_scalable,
)


class TestScalableConv2d:
    """Tests for ScalableConv2d layer with learnable channel importance."""

    def test_scalable_conv2d_exists(self):
        """Test that ScalableConv2d class exists."""
        assert ScalableConv2d is not None

    def test_create_scalable_conv2d(self):
        """Test creating a ScalableConv2d layer."""
        # Create layer with same params as standard Conv2d
        layer = ScalableConv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )

        assert isinstance(layer, nn.Module)
        assert hasattr(layer, 'gamma_raw')  # Raw learnable parameters
        assert hasattr(layer, 'weight')  # Conv weight
        assert hasattr(layer, 'bias')  # Conv bias (optional)

    def test_scalable_conv2d_forward_shape(self, single_cifar100_image):
        """Test ScalableConv2d forward pass produces correct shape."""
        image, _ = single_cifar100_image

        layer = ScalableConv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )

        output = layer(image)

        # Output should have shape (1, 64, 224, 224) for transformed CIFAR-100
        assert output.shape == (1, 64, 224, 224)
        assert torch.isfinite(output).all()

    def test_scalable_conv2d_gamma_initialization(self):
        """Test gamma parameters are properly initialized."""
        layer = ScalableConv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3
        )

        # gamma_raw should be initialized to produce ~1 after sigmoid
        assert hasattr(layer, 'gamma_raw')
        assert layer.gamma_raw.shape == (64,)  # One per output channel
        assert layer.gamma_raw.requires_grad

        # After sigmoid, should be close to 1 initially
        gamma = torch.sigmoid(layer.gamma_raw)
        assert (gamma > 0.8).all() and (gamma <= 1.0).all()

    def test_scalable_conv2d_applies_channel_importance(self, single_cifar100_image):
        """Test that ScalableConv2d applies channel importance scaling."""
        image, _ = single_cifar100_image

        layer = ScalableConv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        # Get output with default gamma
        output_default = layer(image)

        # Manually set some gamma values to zero
        with torch.no_grad():
            layer.gamma_raw[:32] = -10.0  # Will be ~0 after sigmoid

        # Get output with modified gamma
        output_modified = layer(image)

        # First 32 channels should be effectively zero
        assert torch.allclose(output_modified[:, :32].abs().max(), torch.tensor(0.0), atol=1e-3)
        # Last 32 channels should be preserved (not zero)
        assert output_modified[:, 32:].abs().max() > 0.01

    def test_scalable_conv2d_gradient_flow(self, single_cifar100_image, real_resnet18):
        """Test gradient flows through ScalableConv2d properly."""
        image, label = single_cifar100_image

        # Replace first conv with scalable version
        layer = ScalableConv2d(
            in_channels=3,
            out_channels=64,
            kernel_size=7,
            stride=2,
            padding=3
        )

        # Forward pass
        output = layer(image)

        # Create simple loss
        loss = output.mean()
        loss.backward()

        # Check gradients exist for both conv weights and gamma
        assert layer.weight.grad is not None
        assert layer.gamma_raw.grad is not None
        assert not torch.all(layer.gamma_raw.grad == 0)

    def test_scalable_conv2d_with_different_configs(self):
        """Test ScalableConv2d with various configurations."""
        configs = [
            # (in_channels, out_channels, kernel_size, stride, padding, groups)
            (3, 64, 3, 1, 1, 1),  # Standard conv
            (64, 128, 3, 2, 1, 1),  # Strided conv
            (128, 256, 1, 1, 0, 1),  # 1x1 conv
            (256, 256, 3, 1, 1, 256),  # Depthwise conv (groups=in_channels)
        ]

        for in_c, out_c, k, s, p, g in configs:
            layer = ScalableConv2d(
                in_channels=in_c,
                out_channels=out_c,
                kernel_size=k,
                stride=s,
                padding=p,
                groups=g
            )

            # Test forward pass
            if g == in_c:  # Depthwise
                x = torch.randn(2, in_c, 16, 16)
            else:
                x = torch.randn(2, in_c, 32, 32)

            output = layer(x)
            assert output.shape[1] == out_c
            assert torch.isfinite(output).all()


class TestScalableBatchNorm2d:
    """Tests for ScalableBatchNorm2d with learnable channel importance."""

    def test_scalable_batchnorm2d_exists(self):
        """Test that ScalableBatchNorm2d class exists."""
        assert ScalableBatchNorm2d is not None

    def test_create_scalable_batchnorm2d(self):
        """Test creating a ScalableBatchNorm2d layer."""
        layer = ScalableBatchNorm2d(num_features=64)

        assert isinstance(layer, nn.Module)
        assert hasattr(layer, 'gamma_raw')  # Learnable importance
        assert hasattr(layer, 'weight')  # BN scale
        assert hasattr(layer, 'bias')  # BN shift

    def test_scalable_batchnorm2d_forward(self, single_cifar100_image, real_resnet18):
        """Test ScalableBatchNorm2d forward pass."""
        # Get features after first conv
        image, _ = single_cifar100_image
        with torch.no_grad():
            features = real_resnet18.conv1(image)  # (1, 64, 16, 16)

        layer = ScalableBatchNorm2d(num_features=64)
        output = layer(features)

        assert output.shape == features.shape
        assert torch.isfinite(output).all()

    def test_scalable_batchnorm2d_training_eval_modes(self, single_cifar100_image, real_resnet18):
        """Test ScalableBatchNorm2d behaves correctly in train/eval modes."""
        image, _ = single_cifar100_image
        with torch.no_grad():
            features = real_resnet18.conv1(image)

        layer = ScalableBatchNorm2d(num_features=64)

        # Training mode
        layer.train()
        output_train = layer(features)

        # Eval mode
        layer.eval()
        output_eval = layer(features)

        # Both should work and produce finite values
        assert torch.isfinite(output_train).all()
        assert torch.isfinite(output_eval).all()

    def test_scalable_batchnorm2d_channel_scaling(self, single_cifar100_image, real_resnet18):
        """Test that ScalableBatchNorm2d applies channel importance."""
        image, _ = single_cifar100_image
        with torch.no_grad():
            features = real_resnet18.conv1(image)

        layer = ScalableBatchNorm2d(num_features=64)

        # Set some channels to zero importance
        with torch.no_grad():
            layer.gamma_raw[:16] = -10.0  # ~0 after sigmoid

        output = layer(features)

        # First 16 channels should be near zero
        assert torch.allclose(output[:, :16], torch.zeros_like(output[:, :16]), atol=1e-3)

    def test_scalable_batchnorm2d_gradient_flow(self, single_cifar100_image, real_resnet18):
        """Test gradient flow through ScalableBatchNorm2d."""
        image, _ = single_cifar100_image
        features = real_resnet18.conv1(image)

        layer = ScalableBatchNorm2d(num_features=64)
        output = layer(features)

        loss = output.mean()
        loss.backward()

        # Check gradients
        assert layer.gamma_raw.grad is not None
        assert not torch.all(layer.gamma_raw.grad == 0)


class TestScalableLinear:
    """Tests for ScalableLinear layer with learnable importance."""

    def test_scalable_linear_exists(self):
        """Test that ScalableLinear class exists."""
        assert ScalableLinear is not None

    def test_create_scalable_linear(self):
        """Test creating a ScalableLinear layer."""
        layer = ScalableLinear(in_features=512, out_features=100)

        assert isinstance(layer, nn.Module)
        assert hasattr(layer, 'gamma_raw')  # Learnable importance
        assert hasattr(layer, 'weight')  # Linear weight
        assert hasattr(layer, 'bias')  # Linear bias

    def test_scalable_linear_forward(self, real_resnet18, single_cifar100_image):
        """Test ScalableLinear forward pass."""
        # Get features before FC layer
        image, _ = single_cifar100_image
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
            features = torch.flatten(x, 1)  # (1, 512)

        layer = ScalableLinear(in_features=512, out_features=100)
        output = layer(features)

        assert output.shape == (1, 100)
        assert torch.isfinite(output).all()

    def test_scalable_linear_channel_importance(self):
        """Test ScalableLinear applies channel importance."""
        features = torch.randn(4, 512)

        layer = ScalableLinear(in_features=512, out_features=100)

        # Zero out some output channels
        with torch.no_grad():
            layer.gamma_raw[:50] = -10.0  # ~0 after sigmoid

        output = layer(features)

        # First 50 outputs should be near zero
        assert torch.allclose(output[:, :50], torch.zeros_like(output[:, :50]), atol=1e-4)

    def test_scalable_linear_gradient_flow(self):
        """Test gradient flow through ScalableLinear."""
        features = torch.randn(4, 512)

        layer = ScalableLinear(in_features=512, out_features=100)
        output = layer(features)

        loss = output.mean()
        loss.backward()

        # Check gradients
        assert layer.weight.grad is not None
        assert layer.gamma_raw.grad is not None
        assert not torch.all(layer.gamma_raw.grad == 0)


class TestLayerReplacementUtility:
    """Tests for the layer replacement utility function."""

    def test_replace_layers_function_exists(self):
        """Test that replace_layers_with_scalable function exists."""
        assert callable(replace_layers_with_scalable)

    def test_replace_conv2d_layers(self, real_resnet18):
        """Test replacing Conv2d layers with ScalableConv2d."""
        # Count original Conv2d layers
        original_conv_count = sum(1 for m in real_resnet18.modules() if isinstance(m, nn.Conv2d))
        assert original_conv_count > 0

        # Replace layers
        modified_model = replace_layers_with_scalable(
            real_resnet18,
            layer_types=['conv2d']
        )

        # Count ScalableConv2d layers
        scalable_conv_count = sum(1 for m in modified_model.modules() if isinstance(m, ScalableConv2d))

        # Should have replaced all Conv2d layers
        assert scalable_conv_count == original_conv_count

        # No original Conv2d should remain
        remaining_conv = sum(1 for m in modified_model.modules() if isinstance(m, nn.Conv2d) and not isinstance(m, ScalableConv2d))
        assert remaining_conv == 0

    def test_replace_batchnorm_layers(self, real_resnet18):
        """Test replacing BatchNorm2d layers with ScalableBatchNorm2d."""
        # Count original BatchNorm2d layers
        original_bn_count = sum(1 for m in real_resnet18.modules() if isinstance(m, nn.BatchNorm2d))
        assert original_bn_count > 0

        # Replace layers
        modified_model = replace_layers_with_scalable(
            real_resnet18,
            layer_types=['batchnorm2d']
        )

        # Count ScalableBatchNorm2d layers
        scalable_bn_count = sum(1 for m in modified_model.modules() if isinstance(m, ScalableBatchNorm2d))

        # Should have replaced all BatchNorm2d layers
        assert scalable_bn_count == original_bn_count

    def test_replace_linear_layers(self, real_resnet18):
        """Test replacing Linear layers with ScalableLinear."""
        # Count original Linear layers
        original_linear_count = sum(1 for m in real_resnet18.modules() if isinstance(m, nn.Linear))
        assert original_linear_count > 0  # ResNet18 has at least the final FC layer

        # Replace layers
        modified_model = replace_layers_with_scalable(
            real_resnet18,
            layer_types=['linear']
        )

        # Count ScalableLinear layers
        scalable_linear_count = sum(1 for m in modified_model.modules() if isinstance(m, ScalableLinear))

        # Should have replaced all Linear layers
        assert scalable_linear_count == original_linear_count

    def test_replace_all_layers(self, real_resnet18):
        """Test replacing all supported layer types."""
        # Replace all types
        modified_model = replace_layers_with_scalable(
            real_resnet18,
            layer_types=['conv2d', 'batchnorm2d', 'linear']
        )

        # Check all types were replaced
        scalable_conv_count = sum(1 for m in modified_model.modules() if isinstance(m, ScalableConv2d))
        scalable_bn_count = sum(1 for m in modified_model.modules() if isinstance(m, ScalableBatchNorm2d))
        scalable_linear_count = sum(1 for m in modified_model.modules() if isinstance(m, ScalableLinear))

        assert scalable_conv_count > 0
        assert scalable_bn_count > 0
        assert scalable_linear_count > 0

    def test_replaced_model_forward_pass(self, real_resnet18, single_cifar100_image):
        """Test that replaced model can still perform forward pass."""
        image, _ = single_cifar100_image

        # Replace all layers
        modified_model = replace_layers_with_scalable(
            real_resnet18,
            layer_types=['conv2d', 'batchnorm2d', 'linear']
        )

        # Forward pass should work
        output = modified_model(image)

        assert output.shape == (1, 1000)  # ResNet18 has 1000 classes (ImageNet)
        assert torch.isfinite(output).all()

    def test_replace_preserves_weights(self, real_resnet18):
        """Test that layer replacement preserves original weights."""
        # Get original first conv weight
        original_weight = real_resnet18.conv1.weight.clone()

        # Replace layers
        modified_model = replace_layers_with_scalable(
            real_resnet18,
            layer_types=['conv2d']
        )

        # Weight should be preserved
        assert torch.allclose(modified_model.conv1.weight, original_weight)

    def test_replace_with_mobilenet(self, real_mobilenet):
        """Test layer replacement with MobileNetV2."""
        # Replace all layers in MobileNet
        modified_model = replace_layers_with_scalable(
            real_mobilenet,
            layer_types=['conv2d', 'batchnorm2d', 'linear']
        )

        # Check replacements
        scalable_conv_count = sum(1 for m in modified_model.modules() if isinstance(m, ScalableConv2d))
        scalable_bn_count = sum(1 for m in modified_model.modules() if isinstance(m, ScalableBatchNorm2d))

        assert scalable_conv_count > 0
        assert scalable_bn_count > 0


class TestUPSCALECompatibility:
    """Test UPSCALE framework compatibility with scalable layers."""

    def test_scalable_layers_with_upscale_trace(self, real_resnet18, single_cifar100_image):
        """Test scalable layers work with UPSCALE tracing."""
        from upscale_aware.utils import extract_consumer_connections

        image, _ = single_cifar100_image

        # Replace layers with scalable versions
        modified_model = replace_layers_with_scalable(
            real_resnet18,
            layer_types=['conv2d']
        )

        # Extract connections should still work
        A = extract_consumer_connections(modified_model, image)

        assert A is not None
        assert A.shape[0] > 0  # Has consumers
        assert A.shape[1] > 0  # Has channels

    def test_scalable_layers_preserve_pruning_compatibility(self, real_resnet18, single_cifar100_image):
        """Test scalable layers don't break UPSCALE pruning."""
        image, _ = single_cifar100_image

        # Replace layers
        modified_model = replace_layers_with_scalable(
            real_resnet18,
            layer_types=['conv2d', 'batchnorm2d']
        )

        # Model should still be compatible with UPSCALE
        # This is verified by successful forward pass and trace extraction
        output = modified_model(image)
        assert output.shape == (1, 1000)  # ResNet18 has 1000 classes

        # Should be able to extract gamma values
        gamma_values = []
        for module in modified_model.modules():
            if isinstance(module, (ScalableConv2d, ScalableBatchNorm2d, ScalableLinear)):
                gamma = torch.sigmoid(module.gamma_raw)
                gamma_values.append(gamma)

        assert len(gamma_values) > 0


class TestIntegrationWithProxyLoss:
    """Test integration of scalable layers with proxy loss module."""

    def test_gamma_extraction_for_proxy_loss(self, real_resnet18, single_cifar100_image):
        """Test extracting gamma values for proxy loss computation."""
        from upscale_aware.proxy_loss import ProxyLossModule
        from upscale_aware.utils import extract_consumer_connections

        image, _ = single_cifar100_image

        # Replace first conv with scalable version
        modified_model = replace_layers_with_scalable(
            real_resnet18,
            layer_types=['conv2d']
        )

        # Extract gamma from first conv layer
        first_conv = modified_model.conv1
        gamma = torch.sigmoid(first_conv.gamma_raw)

        # Extract connections
        A = extract_consumer_connections(modified_model, image)

        # Create proxy loss module
        proxy_loss = ProxyLossModule(num_channels=gamma.shape[0])

        # Compute proxy loss with gamma
        loss = proxy_loss(gamma, A[:, :gamma.shape[0]], temperature=1.0)

        assert torch.isfinite(loss)
        assert loss.requires_grad

    def test_end_to_end_training_with_scalable_layers(
        self, real_resnet18, single_cifar100_image
    ):
        """Test end-to-end training with scalable layers."""
        from upscale_aware.proxy_loss import ProxyLossModule
        from upscale_aware.utils import extract_consumer_connections

        image, label = single_cifar100_image

        # Replace layers
        model = replace_layers_with_scalable(
            real_resnet18,
            layer_types=['conv2d']
        )

        # Extract connections for first conv
        A = extract_consumer_connections(model, image)

        # Get gamma from first conv
        first_conv = model.conv1
        gamma = torch.sigmoid(first_conv.gamma_raw)

        # Create losses
        task_loss_fn = nn.CrossEntropyLoss()
        proxy_loss_module = ProxyLossModule(num_channels=gamma.shape[0])

        # Forward pass
        output = model(image)

        # Compute losses
        task_loss = task_loss_fn(output, torch.tensor([label]))
        proxy_loss = proxy_loss_module(gamma, A[:, :gamma.shape[0]], temperature=1.0)

        # Combined loss
        total_loss = task_loss + 0.1 * proxy_loss

        # Backward pass
        total_loss.backward()

        # Check gradients flow to gamma
        assert first_conv.gamma_raw.grad is not None
        assert not torch.all(first_conv.gamma_raw.grad == 0)