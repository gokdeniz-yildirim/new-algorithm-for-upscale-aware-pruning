#!/usr/bin/env python3
"""Test the correct MaskingManager API."""

import torch
import torchvision.models as models
from upscale import MaskingManager


def test_masking_api():
    """Test the correct way to use MaskingManager."""

    # Use CUDA when available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create model
    model = models.resnet18(pretrained=False).to(device)

    # Create MaskingManager
    mm = MaskingManager(model)

    # Try different ways to set importance

    # Method 1: Using a callable
    def importance_fn(module):
        """Return importance scores for the module."""
        if hasattr(module, 'out_channels'):
            return torch.rand(module.out_channels).to(device)
        return None

    try:
        mm.importance(importance_fn)
        print("✅ Method 1: importance(callable) works")
    except Exception as e:
        print(f"❌ Method 1 failed: {e}")

    # Try to apply mask
    try:
        mm.mask(amount=0.5)
        print("✅ Mask applied successfully!")
    except Exception as e:
        print(f"❌ Mask failed: {e}")

    # Check if masks are applied
    mask_count = 0
    for name, module in model.named_modules():
        if hasattr(module, 'mask'):
            mask_count += 1
            print(f"  - {name} has mask")

    if mask_count > 0:
        print(f"✅ {mask_count} modules have masks")
    else:
        print("❌ No masks found")


if __name__ == "__main__":
    test_masking_api()