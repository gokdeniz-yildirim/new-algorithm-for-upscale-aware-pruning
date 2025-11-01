"""Patch for UPSCALE library device issues.

The UPSCALE library hardcodes .cuda() in some places, causing device mismatches.
This module provides a patched version that respects the model's device.
"""

import torch
from typing import List, Optional
from upscale.masking.mask import MaskingManager as _OriginalMaskingManager


def segment_model_patched(model, inputs=None, **kwargs):
    """Patched version of segment_model that respects model's device.

    Args:
        model: The model to segment
        inputs: Optional input tensors
        **kwargs: Additional arguments for compatibility (side, method, is_global, etc.)
    """
    # Extract known arguments
    side = kwargs.get('side', None)
    from upscale.pruning.tracing import trace

    # Get model's device
    device = next(model.parameters()).device

    # Create input on the same device as model
    if inputs is None:
        inputs = [torch.rand((1, 3, 224, 224)).to(device)]
    else:
        # Ensure inputs are on the correct device
        inputs = [inp.to(device) for inp in inputs]

    # Call original trace function with device-aware inputs
    y = trace(model, inputs=inputs)

    # Import the rest of the function from original
    from upscale.masking.mask import MaskableModule

    segments = []
    for name, module in model.named_modules():
        if isinstance(module, MaskableModule):
            # Apply side filtering if specified
            if side is None or (hasattr(module, 'side') and module.side == side):
                segments.append(module)

    return segments


class PatchedMaskingManager(_OriginalMaskingManager):
    """Patched MaskingManager that handles device placement correctly."""

    def segments(self):
        """Override segments method to use patched segment_model."""
        if self._segments is None:
            # Use our patched function
            self._segments = segment_model_patched(
                self._model,
                inputs=getattr(self, '_inputs', None)
            )
        return self._segments


def get_device_aware_masking_manager(model):
    """Factory function to create device-aware MaskingManager."""
    manager = PatchedMaskingManager(model)
    return manager


# Monkey patch the original if needed
def apply_device_patch():
    """Apply the device patch to UPSCALE library."""
    import upscale.masking.mask as mask_module
    mask_module.segment_model = segment_model_patched
    print("✅ UPSCALE device patch applied")