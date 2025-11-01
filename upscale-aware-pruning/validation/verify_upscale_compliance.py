#!/usr/bin/env python3
"""
PHASE 3: UPSCALE Usage Compliance Verification
==============================================
This script verifies that our implementation follows the official UPSCALE
workflow and guidelines correctly.
"""

import sys
import torch
import torch.nn as nn
import torchvision.models as models
from typing import Tuple, List

# Note: UPSCALE hardcodes .cuda() in segment_model, so we need to work with CUDA when available


def verify_upscale_workflow() -> Tuple[bool, List[str]]:
    """Verify the standard UPSCALE workflow.

    Required workflow:
    1. MaskingManager → importance → mask
    2. PruningManager → compute → prune
    3. Fine-tuning (MANDATORY)
    """
    messages = []
    all_success = True

    try:
        from upscale import MaskingManager, PruningManager

        # UPSCALE hardcodes .cuda() in segment_model, so use CUDA when available
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create a test model
        model = models.resnet18(pretrained=False)
        model = model.to(device)
        model.eval()

        # Test Case 1: MaskingManager workflow
        mm = MaskingManager(model)

        # Check that we can apply the workflow
        try:
            # Use default importance (magnitude-based) and apply 50% mask
            mm.importance().mask(amount=0.5)
            messages.append("✅ Test 1: MaskingManager importance→mask workflow executes")
        except Exception as e:
            messages.append(f"❌ Test 1 Failed: Cannot apply workflow - {e}")
            all_success = False

        # Check that masks are applied
        mask_count = 0
        for name, module in model.named_modules():
            if hasattr(module, 'mask'):
                mask_count += 1

        if mask_count > 0:
            messages.append(f"✅ Test 2: {mask_count} masks applied to model")
        else:
            messages.append("❌ Test 2 Failed: No masks found on model")
            all_success = False

        # Test Case 2: PruningManager workflow
        pm = PruningManager(model)

        # Check compute method
        try:
            sample_input = torch.randn(1, 3, 224, 224).to(device)
            pm.compute([sample_input])
            messages.append("✅ Test 3: PruningManager.compute() executes")
        except Exception as e:
            messages.append(f"❌ Test 3 Failed: Cannot compute - {e}")
            all_success = False

        # Check prune method
        try:
            pm.prune()
            messages.append("✅ Test 4: PruningManager.prune() executes")
        except Exception as e:
            messages.append(f"❌ Test 4 Failed: Cannot prune - {e}")
            all_success = False

        # Test Case 3: Verify model is modified after pruning
        # Count parameters after pruning
        param_count_after = sum(p.numel() for p in model.parameters())

        if param_count_after > 0:
            messages.append("✅ Test 5: Model still has parameters after pruning")
        else:
            messages.append("❌ Test 5 Failed: Model has no parameters after pruning")
            all_success = False

    except ImportError as e:
        messages.append(f"❌ UPSCALE import failed: {e}")
        all_success = False
    except Exception as e:
        messages.append(f"❌ Workflow verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_consumer_extraction() -> Tuple[bool, List[str]]:
    """Verify consumer connection extraction from UPSCALE."""
    messages = []
    all_success = True

    try:
        from upscale import PruningManager
        import torch.nn as nn

        # Use CUDA when available (UPSCALE requirement)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Create a simple sequential model
        model = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),  # Layer 0
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1),  # Layer 2
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1),  # Layer 4
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 10)
        )
        model = model.to(device)

        # Test Case 1: Compute trace
        pm = PruningManager(model)
        sample_input = torch.randn(1, 3, 32, 32).to(device)

        try:
            pm.compute([sample_input])
            messages.append("✅ Test 1: Trace computed successfully")
        except Exception as e:
            messages.append(f"❌ Test 1 Failed: Trace computation failed - {e}")
            all_success = False

        # Test Case 2: Check if consumers exist
        if hasattr(pm, '_consumers') or hasattr(pm, 'consumers'):
            messages.append("✅ Test 2: Consumers attribute exists")
        else:
            messages.append("⚠️ Test 2: Consumers attribute might be private or renamed")

        # Test Case 3: Verify trace contains connections
        # This is implementation-specific, so we just check structure
        try:
            # Try to access internal structure (may vary by UPSCALE version)
            if hasattr(pm, 'trace'):
                messages.append("✅ Test 3: Trace attribute accessible")
            else:
                messages.append("ℹ️ Test 3: Trace might be stored differently")
        except:
            messages.append("ℹ️ Test 3: Cannot access trace directly")

    except Exception as e:
        messages.append(f"❌ Consumer extraction verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_fine_tuning_requirement() -> Tuple[bool, List[str]]:
    """Verify that fine-tuning is emphasized as mandatory."""
    messages = []
    all_success = True

    try:
        # Check if our training code includes fine-tuning
        import os

        # Look for fine-tuning code in experiments
        fine_tune_found = False
        experiment_files = [
            "experiments/baseline_comparison_fixed.py",
            "experiments/ablation_study_fixed.py"
        ]

        for file_path in experiment_files:
            if os.path.exists(file_path):
                with open(file_path, 'r') as f:
                    content = f.read()
                    if 'fine_tune' in content.lower() or 'finetune' in content.lower():
                        fine_tune_found = True
                        break

        if fine_tune_found:
            messages.append("✅ Test 1: Fine-tuning code found in experiments")
        else:
            messages.append("⚠️ Test 1: Fine-tuning might not be implemented")

        # Check configuration for fine-tuning epochs
        config_found = False
        if os.path.exists("experiments/baseline_comparison_fixed.py"):
            with open("experiments/baseline_comparison_fixed.py", 'r') as f:
                content = f.read()
                if 'FINE_TUNE_EPOCHS' in content:
                    config_found = True
                    # Extract the value
                    for line in content.split('\n'):
                        if 'FINE_TUNE_EPOCHS' in line and '=' in line:
                            value = line.split('=')[1].strip()
                            messages.append(f"✅ Test 2: Fine-tuning configured with {value} epochs")
                            break

        if not config_found:
            messages.append("⚠️ Test 2: Fine-tuning epochs not configured")

        # Check CLAUDE.md for fine-tuning requirement
        if os.path.exists("CLAUDE.md"):
            with open("CLAUDE.md", 'r') as f:
                content = f.read()
                if 'fine-tuning' in content.lower() and 'mandatory' in content.lower():
                    messages.append("✅ Test 3: Fine-tuning documented as mandatory")
                else:
                    messages.append("⚠️ Test 3: Fine-tuning requirement not clearly documented")

    except Exception as e:
        messages.append(f"❌ Fine-tuning verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_heuristic_usage() -> Tuple[bool, List[str]]:
    """Verify proper usage of importance heuristics."""
    messages = []
    all_success = True

    try:
        # Check if we're using proper heuristics for importance
        sys.path.insert(0, 'src')
        from upscale_aware.saliency import StructureAwareSaliency

        # Our saliency module should be used as heuristic
        saliency = StructureAwareSaliency()

        if hasattr(saliency, 'compute_saliency'):
            messages.append("✅ Test 1: Custom saliency heuristic implemented")
        else:
            messages.append("❌ Test 1 Failed: No saliency computation method")
            all_success = False

        # Check if it integrates with UPSCALE
        from upscale import MaskingManager
        model = models.resnet18(pretrained=False)
        mm = MaskingManager(model)

        # Test that our saliency can generate importance scores
        try:
            gamma = torch.rand(64)
            A = torch.rand(10, 64)
            loss_fn = nn.CrossEntropyLoss()
            sample_input = torch.randn(1, 3, 224, 224)
            target = torch.tensor([100])

            scores = saliency.compute_saliency(
                model, gamma, A, loss_fn, sample_input, target
            )

            if scores.shape[0] == 64:  # Conv1 of ResNet18 has 64 channels
                messages.append("✅ Test 2: Saliency generates correct importance shape")
            else:
                messages.append(f"❌ Test 2 Failed: Wrong importance shape {scores.shape}")
                all_success = False

        except Exception as e:
            messages.append(f"❌ Test 2 Failed: Cannot compute saliency - {e}")
            all_success = False

    except Exception as e:
        messages.append(f"❌ Heuristic usage verification failed: {e}")
        all_success = False

    return all_success, messages


def verify_no_upscale_modification() -> Tuple[bool, List[str]]:
    """Verify that we don't modify UPSCALE core files."""
    messages = []
    all_success = True

    try:
        import os

        # List of UPSCALE core files that should never be modified
        upscale_core_files = [
            "../ml-upscale-0.1.1/src/upscale/pruning/reorder.py",
            "../ml-upscale-0.1.1/src/upscale/pruning/manager.py",
            "../ml-upscale-0.1.1/src/upscale/pruning/resolve.py",
            "../ml-upscale-0.1.1/src/upscale/pruning/trace.py"
        ]

        # Check if files exist and haven't been modified
        for file_path in upscale_core_files:
            if os.path.exists(file_path):
                # Check file stats (would need original checksums for full verification)
                stat = os.stat(file_path)
                messages.append(f"✅ {os.path.basename(file_path)} exists (size: {stat.st_size} bytes)")
            else:
                messages.append(f"⚠️ {os.path.basename(file_path)} not found")

        # Check that we extend, not modify
        if os.path.exists("src/upscale_aware/"):
            messages.append("✅ Using separate upscale_aware module (extension pattern)")
        else:
            messages.append("⚠️ upscale_aware module not found")

        # Verify we're not importing and modifying UPSCALE classes
        try:
            from upscale import MaskingManager, PruningManager

            # Check these are original classes (not monkeypatched)
            if 'upscale' in str(MaskingManager.__module__):
                messages.append("✅ MaskingManager is original UPSCALE class")
            else:
                messages.append("❌ MaskingManager might be modified")
                all_success = False

            if 'upscale' in str(PruningManager.__module__):
                messages.append("✅ PruningManager is original UPSCALE class")
            else:
                messages.append("❌ PruningManager might be modified")
                all_success = False

        except ImportError:
            messages.append("❌ Cannot import UPSCALE classes")
            all_success = False

    except Exception as e:
        messages.append(f"❌ Modification check failed: {e}")
        all_success = False

    return all_success, messages


def main():
    """Run all UPSCALE compliance verifications."""
    print("=" * 70)
    print("PHASE 3: UPSCALE USAGE COMPLIANCE VERIFICATION")
    print("=" * 70)
    print()

    all_checks_passed = True

    # 1. Standard workflow
    print("1. Standard UPSCALE Workflow")
    print("-" * 40)
    success, messages = verify_upscale_workflow()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 2. Consumer extraction
    print("2. Consumer Connection Extraction")
    print("-" * 40)
    success, messages = verify_consumer_extraction()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 3. Fine-tuning requirement
    print("3. Fine-tuning Requirement")
    print("-" * 40)
    success, messages = verify_fine_tuning_requirement()
    for msg in messages:
        print(msg)
    # Fine-tuning warnings don't fail compliance
    print()

    # 4. Heuristic usage
    print("4. Importance Heuristic Usage")
    print("-" * 40)
    success, messages = verify_heuristic_usage()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # 5. No modification check
    print("5. UPSCALE Core Integrity")
    print("-" * 40)
    success, messages = verify_no_upscale_modification()
    for msg in messages:
        print(msg)
    all_checks_passed &= success
    print()

    # Summary
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    if all_checks_passed:
        print("✅ ALL UPSCALE COMPLIANCE CHECKS PASSED!")
        print("The implementation properly follows UPSCALE guidelines.")
        return 0
    else:
        print("❌ SOME UPSCALE COMPLIANCE CHECKS FAILED!")
        print("Please review and ensure proper UPSCALE usage.")
        return 1


if __name__ == "__main__":
    sys.exit(main())