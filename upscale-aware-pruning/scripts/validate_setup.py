#!/usr/bin/env python3
"""
Validation script for UPSCALE-Aware Pruning project setup.
Checks that all components are properly installed and configured.
"""

import os
import sys
from pathlib import Path
from typing import List, Tuple, Dict

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# Color codes for terminal output
RED = '\033[0;31m'
GREEN = '\033[0;32m'
YELLOW = '\033[0;33m'
NC = '\033[0m'  # No Color


def print_status(message: str, status: bool, warning: bool = False) -> None:
    """Print colored status message."""
    if status:
        print(f"{GREEN}✅ {message}{NC}")
    elif warning:
        print(f"{YELLOW}⚠️  {message}{NC}")
    else:
        print(f"{RED}❌ {message}{NC}")


def check_directory_structure() -> Tuple[bool, List[str]]:
    """Check if all required directories exist."""
    required_dirs = [
        "src/upscale_aware",
        "tests",
        "experiments",
        "docs",
        "docs/analysis",
        "docs/design",
        "docs/results",
        "data",
        "checkpoints",
        "logs",
        "results",
    ]

    missing_dirs = []
    for dir_path in required_dirs:
        full_path = PROJECT_ROOT / dir_path
        if not full_path.exists():
            missing_dirs.append(dir_path)

    return len(missing_dirs) == 0, missing_dirs


def check_files() -> Tuple[bool, List[str]]:
    """Check if all required files exist."""
    required_files = [
        "CLAUDE.md",
        "README.md",
        "requirements.txt",
        "setup.py",
        "pytest.ini",
        ".gitignore",
        "src/upscale_aware/__init__.py",
        "src/upscale_aware/constants.py",
        "tests/__init__.py",
    ]

    missing_files = []
    for file_path in required_files:
        full_path = PROJECT_ROOT / file_path
        if not full_path.exists():
            missing_files.append(file_path)

    return len(missing_files) == 0, missing_files


def check_documentation() -> Tuple[bool, List[str]]:
    """Check if documentation files are in place."""
    doc_files = [
        "docs/ANALYSIS_REPORT.md",
        "docs/PROJECT_RULES.md",
        "docs/DEVELOPMENT_GUIDE.md",
        "docs/UPSCALE_INTEGRATION_GUIDE.md",
    ]

    missing_docs = []
    for doc_path in doc_files:
        full_path = PROJECT_ROOT / doc_path
        if not full_path.exists():
            missing_docs.append(doc_path)

    return len(missing_docs) == 0, missing_docs


def check_git_setup() -> Tuple[bool, Dict[str, bool]]:
    """Check Git repository setup."""
    git_checks = {
        "repository": (PROJECT_ROOT / ".git").exists(),
        "pre-commit": (PROJECT_ROOT / ".git/hooks/pre-commit").exists(),
    }

    all_pass = all(git_checks.values())
    return all_pass, git_checks


def check_python_imports() -> Tuple[bool, Dict[str, bool]]:
    """Check if required Python packages can be imported."""
    imports = {}

    # Core packages
    try:
        import torch
        imports["torch"] = True
    except ImportError:
        imports["torch"] = False

    try:
        import torchvision
        imports["torchvision"] = True
    except ImportError:
        imports["torchvision"] = False

    # Development packages
    try:
        import pytest
        imports["pytest"] = True
    except ImportError:
        imports["pytest"] = False

    try:
        import mypy
        imports["mypy"] = True
    except ImportError:
        imports["mypy"] = False

    # UPSCALE (may not be available)
    try:
        import upscale
        imports["upscale"] = True
    except ImportError:
        imports["upscale"] = False

    # Our package
    try:
        from upscale_aware import constants
        imports["upscale_aware"] = True
    except ImportError:
        imports["upscale_aware"] = False

    all_critical = imports.get("torch", False) and imports.get("torchvision", False)
    return all_critical, imports


def check_constants_module() -> Tuple[bool, List[str]]:
    """Check if constants module is properly configured."""
    errors = []

    try:
        from upscale_aware import constants

        # Check critical paths
        required_attrs = [
            "UPSCALE_SOURCE",
            "PROJECT_ROOT",
            "SRC_DIR",
            "TESTS_DIR",
        ]

        for attr in required_attrs:
            if not hasattr(constants, attr):
                errors.append(f"Missing attribute: {attr}")

        # Try to validate paths
        try:
            # Don't fail if UPSCALE source doesn't exist yet
            pass
        except Exception as e:
            errors.append(f"Path validation error: {e}")

    except ImportError as e:
        errors.append(f"Cannot import constants: {e}")

    return len(errors) == 0, errors


def run_validation() -> None:
    """Run all validation checks and print report."""
    print("\n" + "="*60)
    print("🔍 UPSCALE-Aware Pruning Setup Validation")
    print("="*60 + "\n")

    all_pass = True

    # 1. Directory Structure
    print("📁 Checking Directory Structure...")
    dirs_ok, missing_dirs = check_directory_structure()
    if dirs_ok:
        print_status("All directories present", True)
    else:
        all_pass = False
        print_status(f"Missing directories: {missing_dirs}", False)

    # 2. Required Files
    print("\n📄 Checking Required Files...")
    files_ok, missing_files = check_files()
    if files_ok:
        print_status("All required files present", True)
    else:
        all_pass = False
        print_status(f"Missing files: {missing_files}", False)

    # 3. Documentation
    print("\n📚 Checking Documentation...")
    docs_ok, missing_docs = check_documentation()
    if docs_ok:
        print_status("All documentation files present", True)
    else:
        all_pass = False
        print_status(f"Missing documentation: {missing_docs}", False)

    # 4. Git Setup
    print("\n🔧 Checking Git Setup...")
    git_ok, git_checks = check_git_setup()
    for check_name, passed in git_checks.items():
        print_status(f"Git {check_name}", passed)
    if not git_ok:
        all_pass = False

    # 5. Python Imports
    print("\n🐍 Checking Python Imports...")
    imports_ok, imports = check_python_imports()
    for package, imported in imports.items():
        if package == "upscale":
            print_status(f"{package} (optional)", imported, warning=not imported)
        else:
            print_status(package, imported)
            if not imported and package != "upscale":
                all_pass = False

    # 6. Constants Module
    print("\n⚙️  Checking Constants Module...")
    const_ok, const_errors = check_constants_module()
    if const_ok:
        print_status("Constants module configured correctly", True)
    else:
        all_pass = False
        for error in const_errors:
            print_status(error, False)

    # Final Summary
    print("\n" + "="*60)
    if all_pass:
        print(f"{GREEN}✅ All validation checks PASSED!{NC}")
        print(f"{GREEN}Project is ready for implementation.{NC}")
    else:
        print(f"{RED}❌ Some validation checks FAILED.{NC}")
        print(f"{RED}Please fix the issues above before proceeding.{NC}")
    print("="*60 + "\n")

    # Return status code
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    run_validation()