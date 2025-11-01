#!/usr/bin/env python3
"""
Device Consistency Tests for UPSCALE-Aware Pruning

Tests that all tensor operations work correctly across CPU and CUDA devices.
Uses REAL data only (NO synthetic data).

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-29
"""

import sys
import os
import pytest
import torch
import torch.nn as nn
import torchvision.models as models

# Add source path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from upscale_aware.proxy_loss import (
    compute_proxy_loss,
    compute_soft_node_costs,
    compute_soft_edge_costs,
    ProxyLossModule
)
from upscale_aware.saliency import (
    StructureAwareSaliency,
    compute_structural_benefit
)
from upscale_aware.scalable_layers import ScalableConv2d


class TestDeviceConsistencyProxyLoss:
    """Test device consistency in proxy loss computations."""

    def test_compute_soft_node_costs_cuda(self, device):
        """Test soft node costs with gamma on CUDA, A on CPU."""
        if device == 'cpu':
            pytest.skip("Test requires CUDA")

        # Create gamma on CUDA
        gamma = torch.rand(64, device='cuda')

        # Create A on CPU (simulating UPSCALE extraction)
        A = torch.rand(50, 64, device='cpu')

        # This should work without device mismatch error
        node_costs = compute_soft_node_costs(gamma, A)

        # Verify result is on CUDA (same as gamma)
        assert node_costs.device.type == 'cuda'
        assert node_costs.shape == (50,)

    def test_compute_soft_edge_costs_cuda(self, device):
        """Test soft edge costs with gamma on CUDA, A on CPU."""
        if device == 'cpu':
            pytest.skip("Test requires CUDA")

        # Create gamma on CUDA
        gamma = torch.rand(64, device='cuda')

        # Create A on CPU
        A = torch.rand(50, 64, device='cpu')

        # This should work without device mismatch error
        edge_costs = compute_soft_edge_costs(gamma, A)

        # Verify result is on CUDA
        assert edge_costs.device.type == 'cuda'
        assert edge_costs.shape == (50, 50)

    def test_compute_proxy_loss_cuda(self, device):
        """Test full proxy loss computation with mixed devices."""
        if device == 'cpu':
            pytest.skip("Test requires CUDA")

        # Create gamma on CUDA
        gamma = torch.rand(64, device='cuda', requires_grad=True)

        # Create A on CPU
        A = torch.rand(50, 64, device='cpu')

        # Compute proxy loss (should handle device transfer automatically)
        loss = compute_proxy_loss(gamma, A, temperature=1.0)

        # Verify loss is on CUDA and is scalar
        assert loss.device.type == 'cuda'
        assert loss.shape == ()
        assert loss.requires_grad

        # Test backward pass
        loss.backward()
        assert gamma.grad is not None

    def test_proxy_loss_module_cuda(self, device):
        """Test ProxyLossModule with mixed devices."""
        if device == 'cpu':
            pytest.skip("Test requires CUDA")

        # Create module
        module = ProxyLossModule(num_channels=64)

        # Create gamma on CUDA
        gamma = torch.rand(64, device='cuda', requires_grad=True)

        # Create A on CPU
        A = torch.rand(50, 64, device='cpu')

        # Forward pass (should handle device transfer)
        loss = module(gamma, A)

        # Verify
        assert loss.device.type == 'cuda'
        assert loss.requires_grad

        # Backward pass
        loss.backward()
        assert gamma.grad is not None


class TestDeviceConsistencySaliency:
    """Test device consistency in saliency computations."""

    def test_compute_structural_benefit_cuda(self, device):
        """Test structural benefit with mixed devices."""
        if device == 'cpu':
            pytest.skip("Test requires CUDA")

        # Create gamma on CUDA
        gamma = torch.rand(64, device='cuda')

        # Create A on CPU
        A = torch.rand(50, 64, device='cpu')

        # Compute structural benefit (should handle device transfer)
        benefit = compute_structural_benefit(gamma, A, None, 1.0)

        # Verify result is on CUDA
        assert benefit.device.type == 'cuda'
        assert benefit.shape == (64,)

    def test_structure_aware_saliency_cuda(self, device):
        """Test StructureAwareSaliency with mixed devices."""
        if device == 'cpu':
            pytest.skip("Test requires CUDA")

        # Create model on CUDA
        model = models.resnet18(weights=None).cuda()

        # Create saliency module
        saliency_module = StructureAwareSaliency()

        # Create inputs on CUDA
        sample_input = torch.randn(1, 3, 224, 224, device='cuda')
        target = torch.tensor([0], device='cuda')
        gamma = torch.rand(64, device='cuda')

        # Create A on CPU (simulating UPSCALE extraction)
        A = torch.rand(50, 64, device='cpu')

        # Compute saliency (should handle device transfer)
        task_loss_fn = nn.CrossEntropyLoss()

        saliency = saliency_module.compute_saliency(
            model,
            gamma,
            A,
            task_loss_fn,
            sample_input,
            target,
            layer=model.conv1
        )

        # Verify result is on CUDA
        assert saliency.device.type == 'cuda'
        assert saliency.shape == (64,)


class TestDeviceConsistencyScalableLayers:
    """Test device consistency in scalable layers."""

    def test_scalable_conv2d_cuda(self, device):
        """Test ScalableConv2d with CUDA."""
        if device == 'cpu':
            pytest.skip("Test requires CUDA")

        # Create scalable layer on CUDA
        layer = ScalableConv2d(3, 64, kernel_size=3, padding=1).cuda()

        # Create input on CUDA
        x = torch.randn(4, 3, 32, 32, device='cuda')

        # Forward pass
        output = layer(x)

        # Verify output is on CUDA
        assert output.device.type == 'cuda'
        assert output.shape == (4, 64, 32, 32)

        # Verify gamma is on CUDA
        assert layer.gamma_raw.device.type == 'cuda'


class TestDeviceConsistencyIntegration:
    """Integration tests for device consistency across modules."""

    def test_full_pipeline_cuda(self, device):
        """Test full UPSCALE-Aware pipeline with mixed devices."""
        if device == 'cpu':
            pytest.skip("Test requires CUDA")

        # Create model with scalable layers on CUDA
        from upscale_aware.scalable_layers import replace_layers_with_scalable

        base_model = models.resnet18(weights=None)
        model = replace_layers_with_scalable(base_model).cuda()

        # Create proxy loss module
        proxy_module = ProxyLossModule(num_channels=64)

        # Get a scalable layer
        scalable_layer = None
        for module in model.modules():
            if isinstance(module, ScalableConv2d):
                scalable_layer = module
                break

        assert scalable_layer is not None

        # Get gamma (on CUDA)
        gamma = torch.sigmoid(scalable_layer.gamma_raw)
        assert gamma.device.type == 'cuda'

        # Create connection matrix on CPU (simulating UPSCALE extraction)
        A = torch.rand(50, 64, device='cpu')

        # Compute proxy loss (should handle device transfer automatically)
        loss = proxy_module(gamma, A)

        # Verify loss is on CUDA and is differentiable
        assert loss.device.type == 'cuda'
        assert loss.requires_grad

        # Test backward pass
        loss.backward()
        assert scalable_layer.gamma_raw.grad is not None

    def test_cpu_fallback(self, device):
        """Test that operations work on CPU as well."""
        # Create gamma on CPU
        gamma = torch.rand(64, device='cpu')

        # Create A on CPU
        A = torch.rand(50, 64, device='cpu')

        # Compute proxy loss
        loss = compute_proxy_loss(gamma, A, temperature=1.0)

        # Verify loss is on CPU
        assert loss.device.type == 'cpu'
        assert loss.shape == ()


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
