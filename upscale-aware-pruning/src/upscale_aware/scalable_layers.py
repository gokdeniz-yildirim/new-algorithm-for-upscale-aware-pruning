"""
Scalable Layers Module for UPSCALE-Aware Pruning.

This module implements learnable channel importance weights (gamma) for
standard PyTorch layers. Each scalable layer applies element-wise
multiplication with sigmoid(gamma) to scale channel outputs:

    output = layer(input) * sigmoid(gamma)

Where gamma is a learnable parameter initialized to produce ~1 after sigmoid,
allowing channels to be gradually pruned during training.

CRITICAL: Implementation follows STRICT TDD with GREEN phase
(minimal code to pass tests).
"""

import torch
import torch.nn as nn
from typing import List, Union
import copy


class ScalableConv2d(nn.Conv2d):
    """Conv2d layer with learnable channel importance weights.

    Extends nn.Conv2d to add learnable gamma parameters that scale
    output channels. Used for gradual channel pruning.

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of convolution kernel
        stride: Stride of convolution
        padding: Padding for convolution
        dilation: Dilation for convolution
        groups: Number of groups for grouped convolution
        bias: Whether to use bias
        padding_mode: Padding mode
        gamma_init: Initial value for gamma_raw (default: 2.0)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, tuple],
        stride: Union[int, tuple] = 1,
        padding: Union[int, tuple] = 0,
        dilation: Union[int, tuple] = 1,
        groups: int = 1,
        bias: bool = True,
        padding_mode: str = 'zeros',
        gamma_init: float = 2.0
    ):
        """Initialize ScalableConv2d layer."""
        super().__init__(
            in_channels, out_channels, kernel_size,
            stride, padding, dilation, groups, bias, padding_mode
        )

        # Initialize gamma_raw to produce ~0.88 after sigmoid
        self.gamma_raw = nn.Parameter(
            torch.full((out_channels,), gamma_init)
        )

        # ═══════════════════════════════════════════════════════════════════
        # Flag to control gamma scaling in forward pass
        # ═══════════════════════════════════════════════════════════════════
        # Purpose: Enable/disable gamma scaling without modifying gamma values
        #
        # Why this is needed:
        #   During training, weights learn to compensate for gamma scaling.
        #   If we simply set gamma=1.0 after training, we break this balance:
        #     - Weights still compensated for OLD gamma values
        #     - But gamma is now 1.0 for all channels
        #     - Result: Network broken, accuracy drops to 1%!
        #
        #   Solution: Disable gamma scaling entirely (not set to 1.0)
        #     - Weights still compensated
        #     - But no gamma applied
        #     - Balance maintained, accuracy preserved! ✅
        #
        # Usage:
        #   During training: use_gamma_scaling = True (default)
        #   After pruning: use_gamma_scaling = False (set in trainer.apply_pruning)
        # ═══════════════════════════════════════════════════════════════════
        self.use_gamma_scaling = True
        # ═══════════════════════════════════════════════════════════════════

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with optional gamma scaling.

        Args:
            x: Input tensor, shape (N, C_in, H, W)

        Returns:
            Scaled output tensor, shape (N, C_out, H', W')
        """
        # Standard convolution
        output = super().forward(x)

        # ═══════════════════════════════════════════════════════════════════
        # Apply gamma scaling only if enabled
        # ═══════════════════════════════════════════════════════════════════
        if self.use_gamma_scaling:
            # Training mode: Apply gamma scaling
            # Gamma learns channel importance
            # Weights compensate for gamma values
            gamma = torch.sigmoid(self.gamma_raw)

            # ═══════════════════════════════════════════════════════════════
            # CRITICAL FIX (1/3): Constrain gamma to a healthy range [0.1, 1.0]
            # This prevents gamma from becoming near-zero, which causes the
            # weight explosion problem (w_effective = w / gamma → ∞ as gamma → 0)
            # ═══════════════════════════════════════════════════════════════
            gamma = torch.clamp(gamma, min=0.1, max=1.0)
            # ═══════════════════════════════════════════════════════════════

            gamma = gamma.view(1, -1, 1, 1)
            scaled_output = output * gamma
            return scaled_output
        else:
            # Pruning mode: No gamma scaling
            # Weights already compensated during training
            # Returning unscaled output maintains the balance
            return output
        # ═══════════════════════════════════════════════════════════════════


class ScalableBatchNorm2d(nn.BatchNorm2d):
    """BatchNorm2d layer with learnable channel importance weights.

    Extends nn.BatchNorm2d to add learnable gamma parameters that scale
    normalized outputs. Used for gradual channel pruning.

    Args:
        num_features: Number of features/channels
        eps: Epsilon for numerical stability
        momentum: Momentum for running stats
        affine: Whether to use learnable affine parameters
        track_running_stats: Whether to track running statistics
        gamma_init: Initial value for gamma_raw
    """

    def __init__(
        self,
        num_features: int,
        eps: float = 1e-5,
        momentum: float = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
        gamma_init: float = 2.0
    ):
        """Initialize ScalableBatchNorm2d layer."""
        super().__init__(
            num_features, eps, momentum, affine, track_running_stats
        )

        # Initialize gamma_raw
        self.gamma_raw = nn.Parameter(
            torch.full((num_features,), gamma_init)
        )

        # ═══════════════════════════════════════════════════════════════════
        # Flag to control gamma scaling in forward pass
        # (Same rationale as ScalableConv2d - see comments there)
        # ═══════════════════════════════════════════════════════════════════
        self.use_gamma_scaling = True
        # ═══════════════════════════════════════════════════════════════════

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with optional gamma scaling.

        Args:
            x: Input tensor, shape (N, C, H, W)

        Returns:
            Scaled normalized output, shape (N, C, H, W)
        """
        # Standard batch normalization
        output = super().forward(x)

        # ═══════════════════════════════════════════════════════════════════
        # Apply gamma scaling only if enabled
        # ═══════════════════════════════════════════════════════════════════
        if self.use_gamma_scaling:
            # Training mode: Apply gamma scaling
            gamma = torch.sigmoid(self.gamma_raw)

            # ═══════════════════════════════════════════════════════════════
            # CRITICAL FIX (2/3): Constrain gamma to a healthy range [0.1, 1.0]
            # This prevents gamma from becoming near-zero, which causes the
            # weight explosion problem (w_effective = w / gamma → ∞ as gamma → 0)
            # ═══════════════════════════════════════════════════════════════
            gamma = torch.clamp(gamma, min=0.1, max=1.0)
            # ═══════════════════════════════════════════════════════════════

            gamma = gamma.view(1, -1, 1, 1)
            scaled_output = output * gamma
            return scaled_output
        else:
            # Pruning mode: No gamma scaling
            return output
        # ═══════════════════════════════════════════════════════════════════


class ScalableLinear(nn.Linear):
    """Linear layer with learnable channel importance weights.

    Extends nn.Linear to add learnable gamma parameters that scale
    output features. Used for gradual channel pruning.

    Args:
        in_features: Number of input features
        out_features: Number of output features
        bias: Whether to use bias
        gamma_init: Initial value for gamma_raw
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gamma_init: float = 2.0
    ):
        """Initialize ScalableLinear layer."""
        super().__init__(in_features, out_features, bias)

        # Initialize gamma_raw
        self.gamma_raw = nn.Parameter(
            torch.full((out_features,), gamma_init)
        )

        # ═══════════════════════════════════════════════════════════════════
        # Flag to control gamma scaling in forward pass
        # (Same rationale as ScalableConv2d - see comments there)
        # ═══════════════════════════════════════════════════════════════════
        self.use_gamma_scaling = True
        # ═══════════════════════════════════════════════════════════════════

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with optional gamma scaling.

        Args:
            x: Input tensor, shape (N, in_features)

        Returns:
            Scaled output tensor, shape (N, out_features)
        """
        # Standard linear transformation
        output = super().forward(x)

        # ═══════════════════════════════════════════════════════════════════
        # Apply gamma scaling only if enabled
        # ═══════════════════════════════════════════════════════════════════
        if self.use_gamma_scaling:
            # Training mode: Apply gamma scaling
            gamma = torch.sigmoid(self.gamma_raw)

            # ═══════════════════════════════════════════════════════════════
            # CRITICAL FIX (3/3): Constrain gamma to a healthy range [0.1, 1.0]
            # This prevents gamma from becoming near-zero, which causes the
            # weight explosion problem (w_effective = w / gamma → ∞ as gamma → 0)
            # ═══════════════════════════════════════════════════════════════
            gamma = torch.clamp(gamma, min=0.1, max=1.0)
            # ═══════════════════════════════════════════════════════════════

            scaled_output = output * gamma
            return scaled_output
        else:
            # Pruning mode: No gamma scaling
            return output
        # ═══════════════════════════════════════════════════════════════════


def replace_layers_with_scalable(
    model: nn.Module,
    layer_types: List[str] = ['conv2d', 'batchnorm2d', 'linear'],
    copy_weights: bool = True,
    gamma_init: float = 2.0
) -> nn.Module:
    """Replace standard layers with scalable versions.

    Recursively replaces Conv2d, BatchNorm2d, and/or Linear layers
    in a model with their scalable counterparts while preserving weights.

    Args:
        model: Model to modify
        layer_types: List of layer types to replace
            Options: 'conv2d', 'batchnorm2d', 'linear'
        copy_weights: Whether to copy weights from original layers
        gamma_init: Initial value for gamma_raw parameters

    Returns:
        Modified model with scalable layers

    Example:
        >>> model = torchvision.models.resnet18()
        >>> scalable_model = replace_layers_with_scalable(model)
    """
    # Create a deep copy to avoid modifying the original
    model = copy.deepcopy(model)

    # Convert layer_types to lowercase for consistency
    layer_types = [lt.lower() for lt in layer_types]

    def replace_module(module: nn.Module, name: str, parent: nn.Module):
        """Replace a single module with scalable version."""
        # Check Conv2d
        if ('conv2d' in layer_types and isinstance(module, nn.Conv2d)
                and not isinstance(module, ScalableConv2d)):
            # Create scalable version with same configuration
            scalable_conv = ScalableConv2d(
                in_channels=module.in_channels,
                out_channels=module.out_channels,
                kernel_size=module.kernel_size,
                stride=module.stride,
                padding=module.padding,  # type: ignore
                dilation=module.dilation,
                groups=module.groups,
                bias=module.bias is not None,
                padding_mode=module.padding_mode,
                gamma_init=gamma_init
            )

            # Copy weights
            if copy_weights:
                scalable_conv.weight.data.copy_(module.weight.data)
                if module.bias is not None and scalable_conv.bias is not None:
                    scalable_conv.bias.data.copy_(module.bias.data)

            # Replace in parent
            setattr(parent, name, scalable_conv)

        # Check BatchNorm2d
        elif ('batchnorm2d' in layer_types
              and isinstance(module, nn.BatchNorm2d)
              and not isinstance(module, ScalableBatchNorm2d)):
            # Create scalable version
            scalable_bn = ScalableBatchNorm2d(
                num_features=module.num_features,
                eps=module.eps,
                momentum=module.momentum,
                affine=module.affine,
                track_running_stats=module.track_running_stats,
                gamma_init=gamma_init
            )

            # Copy weights and buffers
            if copy_weights:
                if (module.affine and module.weight is not None
                        and module.bias is not None):
                    scalable_bn.weight.data.copy_(module.weight.data)
                    scalable_bn.bias.data.copy_(module.bias.data)
                if (module.track_running_stats
                        and module.running_mean is not None
                        and module.running_var is not None):
                    # type: ignore
                    scalable_bn.running_mean.copy_(module.running_mean)
                    # type: ignore
                    scalable_bn.running_var.copy_(module.running_var)
                    if module.num_batches_tracked is not None:
                        scalable_bn.num_batches_tracked.copy_(
                            module.num_batches_tracked)  # type: ignore

            # Replace in parent
            setattr(parent, name, scalable_bn)

        # Check Linear
        elif ('linear' in layer_types and isinstance(module, nn.Linear)
              and not isinstance(module, ScalableLinear)):
            # Create scalable version
            scalable_linear = ScalableLinear(
                in_features=module.in_features,
                out_features=module.out_features,
                bias=module.bias is not None,
                gamma_init=gamma_init
            )

            # Copy weights
            if copy_weights:
                scalable_linear.weight.data.copy_(module.weight.data)
                if (module.bias is not None
                        and scalable_linear.bias is not None):
                    scalable_linear.bias.data.copy_(module.bias.data)

            # Replace in parent
            setattr(parent, name, scalable_linear)

    # Recursively replace layers
    def recursive_replace(parent_module: nn.Module):
        """Recursively traverse and replace layers."""
        for name, child in list(parent_module.named_children()):
            # First, try to replace the child itself
            replace_module(child, name, parent_module)

            # Get the potentially new child (if it was replaced)
            child = getattr(parent_module, name)

            # Then recurse into the child's children
            recursive_replace(child)

    # Start replacement from the model root
    recursive_replace(model)

    return model
