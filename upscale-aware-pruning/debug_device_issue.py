#!/usr/bin/env python3
"""Debug device mismatch issue in UPSCALE compliance."""

import torch
import torch.nn as nn
import torchvision.models as models
from upscale import MaskingManager


def debug_device_issue():
    """Debug the exact device mismatch issue."""

    # Force CPU to avoid any auto-CUDA behavior
    torch.set_default_tensor_type(torch.FloatTensor)
    device = torch.device("cpu")

    print(f"Default device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    # Create model on CPU
    model = models.resnet18(pretrained=False)
    model = model.to(device)
    model.eval()

    print(f"\nModel device: {next(model.parameters()).device}")

    # Create MaskingManager
    mm = MaskingManager(model)

    # Create importance scores on CPU
    importance_scores = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):
            importance = torch.rand(module.out_channels, device=device)
            importance_scores[name] = importance
            print(f"Importance for {name}: device={importance.device}, shape={importance.shape}")

    # Set importance
    mm.importance = importance_scores
    print("\n✅ Importance set successfully")

    # Now try to apply mask - this is where the error occurs
    try:
        print("\nAttempting to apply mask...")
        mm.mask(amount=0.5)
        print("✅ Mask applied successfully!")
    except Exception as e:
        print(f"❌ Error applying mask: {e}")

        # Debug: Check if any model parameter changed device
        for name, param in model.named_parameters():
            if param.device != device:
                print(f"Parameter {name} is on wrong device: {param.device}")

        # Check if MaskingManager creates any internal tensors on wrong device
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    debug_device_issue()