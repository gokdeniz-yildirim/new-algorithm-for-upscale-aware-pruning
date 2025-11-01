"""
Constants module for UPSCALE-Aware Pruning.

This module contains ALL immutable paths and constants for the project.
NEVER hardcode paths - always import from this module.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional


# ==============================================================================
# IMMUTABLE FILE PATHS - NEVER CHANGE THESE!
# ==============================================================================

# UPSCALE Original Sources (READ-ONLY)
UPSCALE_SOURCE: Path = Path("/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/ml-upscale-0.1.1")
UPSCALE_GUIDE: Path = Path("/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE Resmi Kullanım Kılavuzu (v0.1.1).md")
UPSCALE_ANALYSIS: Path = Path("/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE Algoritmasının Derinlemesine Analizi.md")

# Our Documentation (READ-ONLY)
MATH_REPORT: Path = Path("/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE-Aware Pruning_ Sistematik Matematiksel Rapor.md")
PRUNING_DECISIONS: Path = Path("/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/Budama Kararları_ Neye Göre Yapılıyor_.md")
MOTIVATION: Path = Path("/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/UPSCALE-Aware Pruning_ Motivasyon ve Katkı.md")

# Project Root (OUR WORKSPACE)
PROJECT_ROOT: Path = Path("/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/upscale-aware-pruning")

# Project Structure
SRC_DIR: Path = PROJECT_ROOT / "src" / "upscale_aware"
TESTS_DIR: Path = PROJECT_ROOT / "tests"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
DOCS_ANALYSIS_DIR: Path = DOCS_DIR / "analysis"
DOCS_DESIGN_DIR: Path = DOCS_DIR / "design"
DOCS_RESULTS_DIR: Path = DOCS_DIR / "results"

# Data Directory
DATA_DIR: Path = PROJECT_ROOT / "data"
CIFAR10_DIR: Path = DATA_DIR / "cifar10"
CIFAR100_DIR: Path = DATA_DIR / "cifar100"

# Output Directories
CHECKPOINTS_DIR: Path = PROJECT_ROOT / "checkpoints"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
RESULTS_DIR: Path = PROJECT_ROOT / "results"

# ==============================================================================
# PROJECT CONSTANTS
# ==============================================================================

# Version Information
VERSION: str = "0.1.0"
PYTHON_MIN_VERSION: str = "3.8"
TORCH_MIN_VERSION: str = "2.0.0"
UPSCALE_REQUIRED_VERSION: str = "0.1.1"

# Training Constants
DEFAULT_BATCH_SIZE: int = 32
DEFAULT_LEARNING_RATE: float = 0.001
DEFAULT_EPOCHS: int = 10
DEFAULT_FINE_TUNE_EPOCHS: int = 5

# Proxy Loss Constants
DEFAULT_TEMPERATURE: float = 1.0
DEFAULT_TEMPERATURE_FINAL: float = 0.01
DEFAULT_DP_ITERATIONS: int = 10
DEFAULT_PROXY_WEIGHT: float = 0.001
DEFAULT_SPARSITY_WEIGHT: float = 0.0001

# Saliency Constants
DEFAULT_SALIENCY_WEIGHTS: tuple = (1.0, 0.5, 0.2, 0.1, 0.2)
# (task, benefit, degree, between, share)

# Testing Constants
MIN_TEST_COVERAGE: float = 95.0  # Minimum required test coverage
TEST_TIMEOUT: int = 300  # Test timeout in seconds

# Model Names
SUPPORTED_MODELS: List[str] = [
    "resnet18",
    "resnet50",
    "mobilenet_v2",
    "densenet121",
    "efficientnet_b0",
]

# Dataset Names
SUPPORTED_DATASETS: List[str] = [
    "cifar10",
    "cifar100",
    "imagenet",
]

# ==============================================================================
# PATH VALIDATION FUNCTIONS
# ==============================================================================

def validate_path(path: Path, must_exist: bool = True) -> bool:
    """Validate a single path.

    Args:
        path: Path to validate
        must_exist: Whether the path must exist

    Returns:
        True if valid, False otherwise

    Raises:
        FileNotFoundError: If path must exist but doesn't
    """
    if must_exist and not path.exists():
        raise FileNotFoundError(f"Required path does not exist: {path}")
    return True


def validate_all_paths() -> bool:
    """Validate all critical paths exist.

    Returns:
        True if all paths valid

    Raises:
        FileNotFoundError: If any required path doesn't exist
    """
    # Check UPSCALE sources
    validate_path(UPSCALE_SOURCE)
    validate_path(UPSCALE_GUIDE)
    validate_path(UPSCALE_ANALYSIS)

    # Check our documentation
    validate_path(MATH_REPORT)
    validate_path(PRUNING_DECISIONS)
    validate_path(MOTIVATION)

    # Check project structure
    validate_path(PROJECT_ROOT)
    validate_path(SRC_DIR)
    validate_path(TESTS_DIR)

    print("✅ All critical paths validated successfully")
    return True


def create_directories() -> None:
    """Create all necessary directories if they don't exist."""
    directories = [
        SRC_DIR,
        TESTS_DIR,
        EXPERIMENTS_DIR,
        DOCS_DIR,
        DOCS_ANALYSIS_DIR,
        DOCS_DESIGN_DIR,
        DOCS_RESULTS_DIR,
        DATA_DIR,
        CIFAR10_DIR,
        CIFAR100_DIR,
        CHECKPOINTS_DIR,
        LOGS_DIR,
        RESULTS_DIR,
    ]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    print(f"✅ Created/verified {len(directories)} directories")


def get_path_info() -> Dict[str, str]:
    """Get information about all paths.

    Returns:
        Dictionary with path information
    """
    info = {
        "project_root": str(PROJECT_ROOT),
        "upscale_source": str(UPSCALE_SOURCE),
        "src_dir": str(SRC_DIR),
        "tests_dir": str(TESTS_DIR),
        "docs_dir": str(DOCS_DIR),
        "version": VERSION,
    }
    return info


def get_upscale_paths() -> dict:
    """
    Get UPSCALE-specific paths.

    Returns:
        Dictionary with UPSCALE paths
    """
    return {
        "source": UPSCALE_SOURCE,
        "pruning": UPSCALE_SOURCE / "src" / "upscale" / "pruning",
        "masking": UPSCALE_SOURCE / "src" / "upscale" / "masking",
        "utils": UPSCALE_SOURCE / "src" / "upscale" / "utils",
    }


def get_data_paths() -> dict:
    """
    Get data directory paths.

    Returns:
        Dictionary with data paths
    """
    return {
        "cifar10": CIFAR10_DIR,
        "cifar100": CIFAR100_DIR,
    }


def get_experiment_paths() -> dict:
    """
    Get experiment-related paths.

    Returns:
        Dictionary with experiment paths
    """
    return {
        "checkpoints": CHECKPOINTS_DIR,
        "logs": LOGS_DIR,
        "results": RESULTS_DIR,
    }


# ==============================================================================
# VALIDATION ON IMPORT
# ==============================================================================

def _validate_on_import() -> None:
    """Run validation when module is imported."""
    try:
        # Only validate critical paths that must exist
        if not UPSCALE_SOURCE.exists():
            print(f"⚠️ Warning: UPSCALE source not found at {UPSCALE_SOURCE}")
        if not PROJECT_ROOT.exists():
            print(f"⚠️ Warning: Project root not found at {PROJECT_ROOT}")
    except Exception as e:
        print(f"⚠️ Warning during path validation: {e}")


# Run validation on import
_validate_on_import()


# ==============================================================================
# EXPORT CONTROL
# ==============================================================================

__all__ = [
    # Paths
    "UPSCALE_SOURCE",
    "UPSCALE_GUIDE",
    "UPSCALE_ANALYSIS",
    "MATH_REPORT",
    "PRUNING_DECISIONS",
    "MOTIVATION",
    "PROJECT_ROOT",
    "SRC_DIR",
    "TESTS_DIR",
    "EXPERIMENTS_DIR",
    "DOCS_DIR",
    "DATA_DIR",
    "CHECKPOINTS_DIR",
    "LOGS_DIR",
    "RESULTS_DIR",
    # Constants
    "VERSION",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_LEARNING_RATE",
    "DEFAULT_EPOCHS",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_PROXY_WEIGHT",
    "DEFAULT_SALIENCY_WEIGHTS",
    "MIN_TEST_COVERAGE",
    "SUPPORTED_MODELS",
    "SUPPORTED_DATASETS",
    # Functions
    "validate_path",
    "validate_all_paths",
    "create_directories",
    "get_path_info",
]