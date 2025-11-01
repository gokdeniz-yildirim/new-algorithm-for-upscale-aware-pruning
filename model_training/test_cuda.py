#!/usr/bin/env python3
"""
CUDA Capability Validation Script
Tests GPU availability and basic PyTorch CUDA functionality.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-29
"""

import torch
import sys

def print_section(title):
    """Print a formatted section header."""
    print("\n" + "="*60)
    print(title)
    print("="*60)

def test_cuda_availability():
    """Test if CUDA is available."""
    print_section("1. CUDA AVAILABILITY")

    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")

    if not cuda_available:
        print("\n❌ WARNING: CUDA is not available!")
        print("   Training will be EXTREMELY slow on CPU.")
        print("   Please ensure:")
        print("   - NVIDIA GPU is installed")
        print("   - CUDA drivers are installed")
        print("   - PyTorch CUDA version matches CUDA drivers")
        return False

    print("✅ CUDA is available")
    return True

def test_cuda_device_info():
    """Print CUDA device information."""
    print_section("2. CUDA DEVICE INFORMATION")

    if not torch.cuda.is_available():
        print("❌ No CUDA devices found")
        return False

    device_count = torch.cuda.device_count()
    print(f"Number of CUDA devices: {device_count}")
    print()

    for i in range(device_count):
        print(f"Device {i}: {torch.cuda.get_device_name(i)}")
        props = torch.cuda.get_device_properties(i)
        print(f"  - Total memory: {props.total_memory / 1024**3:.2f} GB")
        print(f"  - Compute capability: {props.major}.{props.minor}")
        print(f"  - Multi-processor count: {props.multi_processor_count}")
        print()

    print(f"Current CUDA device: {torch.cuda.current_device()}")
    print(f"CUDA version: {torch.version.cuda}")
    print("✅ Device information retrieved successfully")
    return True

def test_cuda_operations():
    """Test basic CUDA tensor operations."""
    print_section("3. CUDA TENSOR OPERATIONS")

    if not torch.cuda.is_available():
        print("❌ Skipping CUDA operations test (no CUDA available)")
        return False

    try:
        # Test tensor creation on GPU
        print("Creating tensor on GPU...")
        x = torch.randn(1000, 1000, device='cuda')
        print(f"✅ Tensor created: shape={x.shape}, device={x.device}")

        # Test basic operations
        print("\nTesting matrix multiplication...")
        y = torch.randn(1000, 1000, device='cuda')
        z = torch.matmul(x, y)
        print(f"✅ Matrix multiplication successful: shape={z.shape}")

        # Test CPU-GPU transfer
        print("\nTesting CPU-GPU transfer...")
        x_cpu = x.cpu()
        x_gpu = x_cpu.cuda()
        print(f"✅ Transfer successful: CPU → GPU")

        # Test memory allocation
        print("\nTesting memory allocation...")
        allocated = torch.cuda.memory_allocated() / 1024**2
        reserved = torch.cuda.memory_reserved() / 1024**2
        print(f"  - Allocated memory: {allocated:.2f} MB")
        print(f"  - Reserved memory: {reserved:.2f} MB")
        print("✅ Memory allocation working correctly")

        # Clean up
        del x, y, z, x_cpu, x_gpu
        torch.cuda.empty_cache()
        print("\n✅ All CUDA operations successful")
        return True

    except Exception as e:
        print(f"\n❌ CUDA operation failed: {e}")
        return False

def test_pytorch_version():
    """Check PyTorch version compatibility."""
    print_section("4. PYTORCH VERSION")

    print(f"PyTorch version: {torch.__version__}")

    version_parts = torch.__version__.split('.')
    major = int(version_parts[0])
    minor = int(version_parts[1])

    if major < 2:
        print("⚠️  WARNING: PyTorch version is < 2.0")
        print("   Consider upgrading for better performance")
    else:
        print("✅ PyTorch version is compatible")

    return True

def test_model_creation():
    """Test creating a simple model on GPU."""
    print_section("5. MODEL CREATION TEST")

    if not torch.cuda.is_available():
        print("❌ Skipping model test (no CUDA available)")
        return False

    try:
        import torch.nn as nn

        print("Creating simple model...")
        model = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 10)
        ).cuda()

        print("✅ Model created on GPU")

        print("\nTesting forward pass...")
        x = torch.randn(4, 3, 32, 32, device='cuda')
        output = model(x)
        print(f"✅ Forward pass successful: input={x.shape}, output={output.shape}")

        print("\nTesting backward pass...")
        loss = output.sum()
        loss.backward()
        print("✅ Backward pass successful")

        # Clean up
        del model, x, output, loss
        torch.cuda.empty_cache()

        print("\n✅ Model creation and training test passed")
        return True

    except Exception as e:
        print(f"\n❌ Model test failed: {e}")
        return False

def main():
    """Run all CUDA validation tests."""
    print("\n" + "="*60)
    print("CUDA VALIDATION SCRIPT")
    print("Testing PyTorch CUDA functionality")
    print("="*60)

    results = []

    # Run all tests
    results.append(("CUDA Availability", test_cuda_availability()))
    results.append(("Device Information", test_cuda_device_info()))
    results.append(("CUDA Operations", test_cuda_operations()))
    results.append(("PyTorch Version", test_pytorch_version()))
    results.append(("Model Creation", test_model_creation()))

    # Summary
    print_section("VALIDATION SUMMARY")

    all_passed = True
    for test_name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test_name}: {status}")
        if not passed:
            all_passed = False

    print("\n" + "="*60)
    if all_passed:
        print("✅ ALL TESTS PASSED - SYSTEM READY FOR TRAINING")
        print("="*60)
        return 0
    else:
        print("❌ SOME TESTS FAILED - PLEASE FIX ISSUES BEFORE TRAINING")
        print("="*60)
        return 1

if __name__ == '__main__':
    sys.exit(main())
