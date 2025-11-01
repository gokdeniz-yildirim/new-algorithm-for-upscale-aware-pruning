#!/usr/bin/env python3
"""
Verify Installation Script
=========================
Checks that all required packages are properly installed and functional.
"""

import sys
import warnings
warnings.filterwarnings('ignore')

def check_package(name, import_name=None, version_attr='__version__'):
    """Check if a package is installed and get its version."""
    if import_name is None:
        import_name = name

    try:
        module = __import__(import_name)

        # Handle different version attribute names
        if hasattr(module, version_attr):
            version = getattr(module, version_attr)
        elif hasattr(module, 'VERSION'):
            version = module.VERSION
        elif hasattr(module, 'version'):
            if callable(module.version):
                version = module.version()
            else:
                version = module.version
        else:
            version = "unknown"

        return True, version
    except ImportError as e:
        return False, str(e)

def main():
    """Main verification function."""
    print("=" * 60)
    print("VERIFYING UPSCALE-AWARE PRUNING ENVIRONMENT")
    print("=" * 60)
    print()

    # Categories of packages to check
    categories = {
        "Core Deep Learning": [
            ("torch", "torch"),
            ("torchvision", "torchvision"),
            ("torchaudio", "torchaudio"),
        ],
        "Scientific Computing": [
            ("numpy", "numpy"),
            ("scipy", "scipy"),
            ("scikit-learn", "sklearn"),
            ("pandas", "pandas"),
        ],
        "Visualization": [
            ("matplotlib", "matplotlib"),
            ("seaborn", "seaborn"),
        ],
        "System Monitoring": [
            ("psutil", "psutil"),
            ("GPUtil", "GPUtil"),
        ],
        "Testing & Quality": [
            ("pytest", "pytest"),
            ("pytest-cov", "pytest_cov"),
            ("mypy", "mypy"),
            ("flake8", "flake8"),
            ("black", "black"),
            ("isort", "isort"),
        ],
        "Statistical Analysis": [
            ("statsmodels", "statsmodels"),
        ],
        "Experiment Tracking": [
            ("tensorboard", "tensorboard"),
            ("h5py", "h5py"),
        ],
        "Utilities": [
            ("tqdm", "tqdm"),
            ("pyyaml", "yaml"),
            ("toml", "toml"),
            ("loguru", "loguru"),
        ],
        "Jupyter Support": [
            ("jupyter", "jupyter"),
            ("notebook", "notebook"),
            ("ipywidgets", "ipywidgets"),
        ],
        "Vision Models": [
            ("timm", "timm"),
        ]
    }

    all_success = True
    failed_packages = []

    for category, packages in categories.items():
        print(f"\n{category}:")
        print("-" * 40)

        for package_name, import_name in packages:
            success, result = check_package(package_name, import_name)

            if success:
                # Truncate long version strings
                if isinstance(result, str) and len(result) > 20:
                    result = result[:20] + "..."
                print(f"  ✅ {package_name:<20} {result}")
            else:
                print(f"  ❌ {package_name:<20} FAILED")
                failed_packages.append((package_name, result))
                all_success = False

    # Special checks
    print("\n" + "=" * 60)
    print("SPECIAL CHECKS")
    print("=" * 60)

    # Check PyTorch GPU availability
    print("\nPyTorch GPU Support:")
    print("-" * 40)
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"  ✅ CUDA Available: {gpu_name} ({gpu_count} GPU(s))")
        else:
            print("  ⚠️  CUDA Not Available (CPU mode only)")
    except Exception as e:
        print(f"  ❌ Error checking CUDA: {e}")

    # Check Python version
    print("\nPython Version:")
    print("-" * 40)
    python_version = sys.version_info
    if python_version.major == 3 and python_version.minor >= 8:
        print(f"  ✅ Python {python_version.major}.{python_version.minor}.{python_version.micro}")
    else:
        print(f"  ⚠️  Python {python_version.major}.{python_version.minor}.{python_version.micro} (recommended: ≥3.8)")

    # Test critical imports
    print("\nCritical Import Tests:")
    print("-" * 40)

    critical_tests = [
        ("PyTorch tensor operations", lambda: __import__('torch').randn(10, 10).mean()),
        ("NumPy array operations", lambda: __import__('numpy').random.randn(10, 10).mean()),
        ("Pandas DataFrame", lambda: __import__('pandas').DataFrame({'a': [1, 2, 3]})),
    ]

    # Special test for matplotlib (needs different handling)
    try:
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend
        import matplotlib.pyplot as plt
        fig = plt.figure()
        plt.close(fig)
        print(f"  ✅ Matplotlib figure creation")
    except Exception as e:
        print(f"  ❌ Matplotlib figure creation: {str(e)[:50]}")
        all_success = False

    for test_name, test_func in critical_tests:
        try:
            test_func()
            print(f"  ✅ {test_name}")
        except Exception as e:
            print(f"  ❌ {test_name}: {str(e)[:50]}")
            all_success = False

    # Summary
    print("\n" + "=" * 60)
    print("INSTALLATION SUMMARY")
    print("=" * 60)

    if all_success:
        print("\n✅ ALL PACKAGES INSTALLED SUCCESSFULLY!")
        print("\nYour environment is ready for UPSCALE-Aware Pruning experiments.")
        print("\nNext steps:")
        print("  1. Run experiments: python run_real_experiments.py --dry-run")
        print("  2. Check GPU: python run_real_experiments.py --gpu 0")
        print("  3. Start baseline comparison: python experiments/baseline_comparison_fixed.py")
        return 0
    else:
        print("\n❌ SOME PACKAGES FAILED TO INSTALL")
        print("\nFailed packages:")
        for pkg, error in failed_packages:
            print(f"  - {pkg}: {error[:100]}")
        print("\nPlease install missing packages with:")
        print("  pip install -r requirements.txt")
        return 1

if __name__ == "__main__":
    sys.exit(main())