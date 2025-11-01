#!/usr/bin/env python3
"""
Experiment Configuration for UPSCALE-Aware Pruning Real Experiments

This configuration file contains ALL paths, hyperparameters, and settings
for reproducible experiments on trained ResNet50 CIFAR-100 model.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-29
"""

import os
from pathlib import Path

# ============================================================================
# CRITICAL PATHS (VALIDATED AT RUNTIME)
# ============================================================================

class Paths:
    """All file paths for experiments."""

    # Project roots
    PROJECT_ROOT = Path("/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon")
    UPSCALE_AWARE_ROOT = PROJECT_ROOT / "upscale-aware-pruning"
    MODEL_TRAINING_ROOT = PROJECT_ROOT / "model_training"
    EXPERIMENTS_ROOT = PROJECT_ROOT / "real_experiments"

    # Trained model (CRITICAL: 74.59% baseline)
    TRAINED_MODEL = MODEL_TRAINING_ROOT / "checkpoints" / "best_model.pth"

    # Real CIFAR-100 dataset
    CIFAR100_ROOT = MODEL_TRAINING_ROOT / "data"

    # UPSCALE-Aware implementation
    UPSCALE_AWARE_SRC = UPSCALE_AWARE_ROOT / "src"

    # Experiment outputs
    RESULTS_DIR = EXPERIMENTS_ROOT / "results"
    CHECKPOINTS_DIR = EXPERIMENTS_ROOT / "checkpoints"
    LOGS_DIR = EXPERIMENTS_ROOT / "logs"
    FIGURES_DIR = EXPERIMENTS_ROOT / "figures"

    # Checkpoint subdirectories
    UPSCALE_AWARE_CHECKPOINTS = CHECKPOINTS_DIR / "upscale_aware_pruned"
    LAMP_CHECKPOINTS = CHECKPOINTS_DIR / "lamp_pruned"
    FPGM_CHECKPOINTS = CHECKPOINTS_DIR / "fpgm_pruned"
    HRANK_CHECKPOINTS = CHECKPOINTS_DIR / "hrank_pruned"

    @classmethod
    def validate_all(cls):
        """Validate all critical paths exist."""
        critical_paths = [
            (cls.TRAINED_MODEL, "Trained model checkpoint"),
            (cls.CIFAR100_ROOT, "CIFAR-100 dataset"),
            (cls.UPSCALE_AWARE_SRC, "UPSCALE-Aware source code"),
        ]

        missing = []
        for path, description in critical_paths:
            if not path.exists():
                missing.append(f"{description}: {path}")

        if missing:
            raise FileNotFoundError(
                "Critical paths missing:\n" + "\n".join(f"  - {m}" for m in missing)
            )

        print("✅ All critical paths validated")
        return True


# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

class ModelConfig:
    """ResNet50 CIFAR-100 model configuration."""

    # Architecture
    MODEL_NAME = "resnet50"
    NUM_CLASSES = 100  # CIFAR-100
    INPUT_SIZE = (32, 32, 3)

    # Expected baseline (from training)
    BASELINE_ACCURACY = 74.59  # Target accuracy before pruning
    ACCURACY_TOLERANCE = 2.0   # ±2% tolerance

    # Model adaptation flags (for loading)
    ADAPTED_FOR_CIFAR = True
    CONV1_KERNEL_SIZE = 3
    CONV1_STRIDE = 1
    MAXPOOL_REMOVED = True


# ============================================================================
# DATASET CONFIGURATION
# ============================================================================

class DataConfig:
    """CIFAR-100 dataset configuration."""

    # Dataset
    DATASET_NAME = "CIFAR-100"
    NUM_CLASSES = 100

    # Data loading
    BATCH_SIZE = 128
    NUM_WORKERS = 4
    PIN_MEMORY = True

    # Normalization (CIFAR-100 specific)
    MEAN = [0.5071, 0.4867, 0.4408]
    STD = [0.2675, 0.2565, 0.2761]

    # Data augmentation (for fine-tuning)
    USE_AUGMENTATION = True
    RANDOM_CROP_PADDING = 4
    RANDOM_HORIZONTAL_FLIP = True


# ============================================================================
# PRUNING CONFIGURATION
# ============================================================================

class PruningConfig:
    """Pruning experiment configuration."""

    # Pruning ratios to test
    PRUNING_RATIOS = [0.3, 0.5, 0.7]  # 30%, 50%, 70%

    # Fine-tuning after pruning (MANDATORY!)
    FINE_TUNE_EPOCHS = 5
    FINE_TUNE_LR = 0.001
    FINE_TUNE_MOMENTUM = 0.9
    FINE_TUNE_WEIGHT_DECAY = 5e-4

    # Evaluation
    EVAL_BATCH_SIZE = 128


# ============================================================================
# UPSCALE-AWARE SPECIFIC CONFIGURATION
# ============================================================================

class UPSCALEAwareConfig:
    """UPSCALE-Aware method hyperparameters."""

    # Loss weights
    # Note: Proxy loss is now normalized by number of nodes (see proxy_loss.py)
    # Lambda values represent the relative contribution to total loss
    #
    # ═══════════════════════════════════════════════════════════════════
    # RECOMMENDED FIX: Reduce lambda pressure to prevent gamma divergence.
    # Lower lambda values reduce the strength of regularization losses that
    # may be encouraging gamma to drift to extreme values.
    # ═══════════════════════════════════════════════════════════════════
    LAMBDA_PROXY = 0.05     # Was 0.1 (proxy loss contributes ~5% to total loss)
    LAMBDA_SALIENCY = 0.025 # Was 0.05 (saliency loss contributes ~2.5% to total loss)
    # ═══════════════════════════════════════════════════════════════════
    TEMPERATURE = 1.0

    # Saliency
    SALIENCY_WEIGHTS = [0.4, 0.3, 0.3]  # [task, structure, degree]

    # Training
    NUM_EPOCHS = 10
    LEARNING_RATE = 0.01

    # Temperature annealing
    TEMPERATURE_ANNEALING = True
    TEMPERATURE_MIN = 0.1
    TEMPERATURE_MAX = 2.0


# ============================================================================
# BASELINE METHODS CONFIGURATION
# ============================================================================

class BaselineConfig:
    """Baseline pruning methods configuration."""

    # LAMP (Gradient-based importance)
    LAMP = {
        'name': 'LAMP',
        'description': 'Layer-Adaptive Magnitude-based Pruning',
        'importance_metric': 'gradient'
    }

    # FPGM (Geometric median)
    FPGM = {
        'name': 'FPGM',
        'description': 'Filter Pruning via Geometric Median',
        'importance_metric': 'geometric_median'
    }

    # HRank (SVD-based rank)
    HRANK = {
        'name': 'HRank',
        'description': 'Filter Pruning using High-Rank Feature Map',
        'importance_metric': 'rank'
    }


# ============================================================================
# EXPERIMENT CONFIGURATION
# ============================================================================

class ExperimentConfig:
    """General experiment settings."""

    # Reproducibility
    RANDOM_SEED = 42
    DETERMINISTIC = True
    BENCHMARK = False

    # Statistical rigor
    NUM_RUNS = 5  # Multiple runs for statistical significance

    # Device
    DEVICE = 'cuda'  # GPU required

    # Logging
    LOG_LEVEL = 'INFO'
    LOG_FREQUENCY = 50  # Log every 50 batches

    # Checkpointing
    SAVE_CHECKPOINTS = True
    SAVE_FREQUENCY = 1  # Save after each pruning ratio


# ============================================================================
# ABLATION STUDY CONFIGURATION
# ============================================================================

class AblationConfig:
    """Ablation study variants."""

    VARIANTS = {
        'full': {
            'name': 'Full Method',
            'proxy_loss': True,
            'saliency': True,
            'lambda_proxy': 0.1,
            'lambda_saliency': 0.05
        },
        'no_proxy': {
            'name': 'No Proxy Loss',
            'proxy_loss': False,
            'saliency': True,
            'lambda_proxy': 0.0,
            'lambda_saliency': 0.05
        },
        'no_saliency': {
            'name': 'No Saliency',
            'proxy_loss': True,
            'saliency': False,
            'lambda_proxy': 0.1,
            'lambda_saliency': 0.0
        },
        'baseline': {
            'name': 'Baseline',
            'proxy_loss': False,
            'saliency': False,
            'lambda_proxy': 0.0,
            'lambda_saliency': 0.0
        }
    }


# ============================================================================
# SCALING ANALYSIS CONFIGURATION
# ============================================================================

class ScalingConfig:
    """Scaling analysis configuration."""

    # Pruning ratios (finer granularity)
    PRUNING_RATIOS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    # Models to test (future work)
    MODELS = ['resnet50']  # Can add resnet18, resnet101, etc.


# ============================================================================
# MRAP VERIFICATION CONFIGURATION
# ============================================================================

class MRAPConfig:
    """MRAP measurement configuration."""

    # Sample sizes for MRAP measurement
    SAMPLE_SIZES = [10, 50, 100, 500, 1000]

    # Comparison methods
    COMPARE_RANDOM = True
    COMPARE_MAGNITUDE = True
    COMPARE_GRADIENT = True


# ============================================================================
# VISUALIZATION CONFIGURATION
# ============================================================================

class VisConfig:
    """Visualization settings."""

    # Figure settings
    FIGURE_DPI = 300
    FIGURE_FORMAT = 'png'
    FIGURE_SIZE = (10, 6)

    # Style
    STYLE = 'seaborn-v0_8-paper'
    FONT_SIZE = 12

    # Colors
    COLORS = {
        'upscale_aware': '#2E86AB',
        'lamp': '#A23B72',
        'fpgm': '#F18F01',
        'hrank': '#C73E1D',
        'baseline': '#6A994E'
    }


# ============================================================================
# REPORT CONFIGURATION
# ============================================================================

class ReportConfig:
    """Report generation settings."""

    # Report format
    GENERATE_PDF = True
    GENERATE_LATEX = True
    GENERATE_HTML = False

    # Content
    INCLUDE_FIGURES = True
    INCLUDE_TABLES = True
    INCLUDE_STATISTICAL_TESTS = True

    # Statistical tests
    SIGNIFICANCE_LEVEL = 0.05  # p < 0.05
    USE_TTEST = True
    USE_ANOVA = True


# ============================================================================
# VALIDATION FUNCTION
# ============================================================================

def validate_configuration():
    """Validate all configuration settings."""
    print("="*60)
    print("CONFIGURATION VALIDATION")
    print("="*60)

    # Validate paths
    try:
        Paths.validate_all()
    except FileNotFoundError as e:
        print(f"❌ Path validation failed: {e}")
        return False

    # Validate CUDA
    import torch
    if not torch.cuda.is_available():
        print("❌ CUDA not available but required for experiments")
        return False
    print(f"✅ CUDA available: {torch.cuda.get_device_name(0)}")

    # Validate model checkpoint
    import torch
    try:
        checkpoint = torch.load(Paths.TRAINED_MODEL)
        accuracy = checkpoint.get('test_acc', None)
        if accuracy is None:
            print("⚠️  Warning: Checkpoint missing test_acc field")
        else:
            print(f"✅ Trained model loaded: {accuracy:.2f}% accuracy")

            # Check if accuracy matches expected baseline
            if abs(accuracy - ModelConfig.BASELINE_ACCURACY) > ModelConfig.ACCURACY_TOLERANCE:
                print(f"⚠️  Warning: Accuracy {accuracy:.2f}% differs from expected {ModelConfig.BASELINE_ACCURACY}%")
    except Exception as e:
        print(f"❌ Failed to load model checkpoint: {e}")
        return False

    # Validate UPSCALE-Aware implementation
    import sys
    sys.path.insert(0, str(Paths.UPSCALE_AWARE_SRC))
    try:
        from upscale_aware.trainer import UPSCALEAwareTrainer
        from upscale_aware.proxy_loss import ProxyLossModule
        from upscale_aware.saliency import StructureAwareSaliency
        print("✅ UPSCALE-Aware implementation imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import UPSCALE-Aware: {e}")
        return False

    print("\n" + "="*60)
    print("✅ ALL CONFIGURATION VALIDATED")
    print("="*60)
    return True


# ============================================================================
# CONFIGURATION SUMMARY
# ============================================================================

def print_configuration_summary():
    """Print a summary of the configuration."""
    print("\n" + "="*60)
    print("EXPERIMENT CONFIGURATION SUMMARY")
    print("="*60)

    print(f"\nModel: {ModelConfig.MODEL_NAME}")
    print(f"Dataset: {DataConfig.DATASET_NAME}")
    print(f"Baseline Accuracy: {ModelConfig.BASELINE_ACCURACY}%")
    print(f"Pruning Ratios: {PruningConfig.PRUNING_RATIOS}")
    print(f"Fine-tune Epochs: {PruningConfig.FINE_TUNE_EPOCHS}")
    print(f"Statistical Runs: {ExperimentConfig.NUM_RUNS}")
    print(f"Device: {ExperimentConfig.DEVICE}")

    print("\nUPSCALE-Aware Hyperparameters:")
    print(f"  λ_proxy: {UPSCALEAwareConfig.LAMBDA_PROXY}")
    print(f"  λ_saliency: {UPSCALEAwareConfig.LAMBDA_SALIENCY}")
    print(f"  Temperature: {UPSCALEAwareConfig.TEMPERATURE}")

    print("\nBaseline Methods:")
    for method in [BaselineConfig.LAMP, BaselineConfig.FPGM, BaselineConfig.HRANK]:
        print(f"  - {method['name']}: {method['description']}")

    print("\nOutput Directories:")
    print(f"  Results: {Paths.RESULTS_DIR}")
    print(f"  Checkpoints: {Paths.CHECKPOINTS_DIR}")
    print(f"  Logs: {Paths.LOGS_DIR}")
    print(f"  Figures: {Paths.FIGURES_DIR}")

    print("="*60)


if __name__ == '__main__':
    # Validate configuration when run directly
    if validate_configuration():
        print_configuration_summary()
    else:
        print("\n❌ Configuration validation failed!")
        exit(1)
