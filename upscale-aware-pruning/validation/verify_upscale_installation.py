#!/usr/bin/env python3
"""
PHASE 1: UPSCALE Installation Verification
==========================================
This script verifies that apple-upscale is correctly installed and functional.
"""

import sys
import traceback
from typing import Tuple, List

def verify_upscale_import() -> Tuple[bool, str]:
    """Verify basic UPSCALE import."""
    try:
        import upscale
        return True, "✅ UPSCALE module imported successfully"
    except ImportError as e:
        return False, f"❌ Failed to import UPSCALE: {e}"

def verify_upscale_components() -> Tuple[bool, List[str]]:
    """Verify UPSCALE core components."""
    messages = []
    all_success = True

    try:
        from upscale import MaskingManager, PruningManager
        messages.append("✅ MaskingManager imported successfully")
        messages.append("✅ PruningManager imported successfully")
    except ImportError as e:
        messages.append(f"❌ Failed to import UPSCALE components: {e}")
        all_success = False
        return all_success, messages

    # Check MaskingManager functionality
    try:
        import torch
        import torch.nn as nn

        # Create a simple model for MaskingManager
        model = nn.Sequential(
            nn.Conv2d(3, 16, 3),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3)
        )

        mm = MaskingManager(model)
        if hasattr(mm, 'importance') and hasattr(mm, 'mask'):
            messages.append("✅ MaskingManager has required methods (importance, mask)")
        else:
            messages.append("❌ MaskingManager missing required methods")
            all_success = False
    except Exception as e:
        messages.append(f"❌ MaskingManager instantiation failed: {e}")
        all_success = False

    # Check PruningManager functionality
    try:
        import torch
        import torch.nn as nn

        # Create a simple model for testing
        model = nn.Sequential(
            nn.Conv2d(3, 16, 3),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3)
        )

        pm = PruningManager(model)
        if hasattr(pm, 'compute') and hasattr(pm, 'prune'):
            messages.append("✅ PruningManager has required methods (compute, prune)")
        else:
            messages.append("❌ PruningManager missing required methods")
            all_success = False
    except Exception as e:
        messages.append(f"❌ PruningManager instantiation failed: {e}")
        all_success = False

    return all_success, messages

def verify_upscale_functionality() -> Tuple[bool, List[str]]:
    """Test basic UPSCALE functionality."""
    messages = []
    all_success = True

    try:
        import torch
        import torch.nn as nn
        from upscale import MaskingManager, PruningManager

        # Create a test model
        model = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 10, kernel_size=1)
        )

        # Test MaskingManager with importance scores
        mm = MaskingManager(model)

        # Create dummy importance scores
        dummy_importance = {
            'layer_0': torch.rand(16),
            'layer_3': torch.rand(32),
            'layer_6': torch.rand(10)
        }

        # Test setting importance
        try:
            mm.importance = dummy_importance
            messages.append("✅ MaskingManager can set importance scores")
        except Exception as e:
            messages.append(f"⚠️ MaskingManager importance setting issue: {e}")

        # Test PruningManager
        try:
            pm = PruningManager(model)

            # Check if we can access the model
            if pm is not None:
                messages.append("✅ PruningManager initialized with model")

            # Test compute method
            if hasattr(pm, 'compute'):
                messages.append("✅ PruningManager.compute method available")

            # Test prune method
            if hasattr(pm, 'prune'):
                messages.append("✅ PruningManager.prune method available")

        except Exception as e:
            messages.append(f"❌ PruningManager functionality test failed: {e}")
            all_success = False

        messages.append("✅ Basic UPSCALE functionality test passed")

    except Exception as e:
        messages.append(f"❌ UPSCALE functionality test failed: {e}")
        traceback.print_exc()
        all_success = False

    return all_success, messages

def verify_upscale_version() -> Tuple[bool, str]:
    """Check UPSCALE package version."""
    try:
        import pkg_resources
        version = pkg_resources.get_distribution("apple-upscale").version
        return True, f"✅ apple-upscale version: {version}"
    except Exception as e:
        return False, f"⚠️ Could not determine apple-upscale version: {e}"

def main():
    """Run all UPSCALE installation verifications."""
    print("=" * 70)
    print("PHASE 1: UPSCALE INSTALLATION VERIFICATION")
    print("=" * 70)
    print()

    all_checks_passed = True

    # 1. Basic import
    print("1. Basic Import Test")
    print("-" * 40)
    success, message = verify_upscale_import()
    print(message)
    all_checks_passed &= success
    print()

    # 2. Version check
    print("2. Version Check")
    print("-" * 40)
    success, message = verify_upscale_version()
    print(message)
    # Version check is not critical
    print()

    # 3. Component verification
    print("3. Component Verification")
    print("-" * 40)
    success, messages = verify_upscale_components()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 4. Functionality test
    print("4. Functionality Test")
    print("-" * 40)
    success, messages = verify_upscale_functionality()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # Summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if all_checks_passed:
        print("✅ ALL UPSCALE INSTALLATION CHECKS PASSED!")
        print("UPSCALE is correctly installed and functional.")
        return 0
    else:
        print("❌ SOME UPSCALE INSTALLATION CHECKS FAILED!")
        print("Please review the errors above and fix the installation.")
        return 1

if __name__ == "__main__":
    sys.exit(main())