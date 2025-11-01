"""
Experiment configuration for UPSCALE-Aware Pruning benchmarking.

This module defines all experimental settings for reproducible research,
including models, pruning methods, hyperparameters, and evaluation metrics.
"""

import torch
import numpy as np
import random
from pathlib import Path
from typing import Dict, List, Any
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from upscale_aware.constants import RESULTS_DIR, CHECKPOINTS_DIR

# ============================================================================
# REPRODUCIBILITY SETTINGS
# ============================================================================

RANDOM_SEED = 42

def set_random_seed(seed: int = RANDOM_SEED):
    """Set random seed for reproducibility.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Set seed on import
set_random_seed()

# ============================================================================
# MODELS TO TEST
# ============================================================================

MODELS = {
    'resnet18': {
        'module': 'torchvision.models',
        'name': 'resnet18',
        'pretrained': True,
        'num_classes': 100,  # CIFAR-100
        'input_size': (3, 224, 224),
    },
    'resnet50': {
        'module': 'torchvision.models',
        'name': 'resnet50',
        'pretrained': True,
        'num_classes': 100,
        'input_size': (3, 224, 224),
    },
    'mobilenet_v2': {
        'module': 'torchvision.models',
        'name': 'mobilenet_v2',
        'pretrained': True,
        'num_classes': 100,
        'input_size': (3, 224, 224),
    },
}

# ============================================================================
# PRUNING METHODS
# ============================================================================

PRUNING_METHODS = {
    'upscale_aware': {
        'name': 'UPSCALE-Aware (Ours)',
        'implementation': 'upscale_aware.trainer.UPSCALEAwareTrainer',
        'color': '#FF6B6B',  # Red for our method
        'marker': 'o',
    },
    'lamp': {
        'name': 'LAMP',
        'implementation': 'baselines.lamp.LAMPPruner',
        'color': '#4ECDC4',  # Teal
        'marker': 's',
    },
    'fpgm': {
        'name': 'FPGM',
        'implementation': 'baselines.fpgm.FPGMPruner',
        'color': '#45B7D1',  # Blue
        'marker': '^',
    },
    'hrank': {
        'name': 'HRank',
        'implementation': 'baselines.hrank.HRankPruner',
        'color': '#96CEB4',  # Green
        'marker': 'D',
    },
}

# ============================================================================
# PRUNING RATIOS
# ============================================================================

PRUNING_RATIOS = [0.1, 0.3, 0.5, 0.7]  # 10%, 30%, 50%, 70% pruning

# ============================================================================
# TRAINING CONFIGURATION
# ============================================================================

TRAINING_CONFIG = {
    # Basic training
    'learning_rate': 0.001,
    'num_epochs': 20,  # Reduced for experiments
    'fine_tune_epochs': 5,  # MANDATORY per UPSCALE guide
    'batch_size': 128,
    'weight_decay': 5e-4,

    # UPSCALE-Aware specific
    'lambda_proxy': 0.5,  # Proxy loss weight
    'lambda_saliency': 0.2,  # Saliency loss weight
    'temperature': 1.0,  # Validated temperature
    'temperature_annealing': True,
    'temperature_min': 0.1,
    'temperature_max': 5.0,

    # Optimization
    'optimizer': 'Adam',
    'scheduler': 'CosineAnnealingLR',
    'scheduler_T_max': 20,

    # Device
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_workers': 4,

    # Validation
    'validate_every': 1,
    'save_best_only': True,
}

# ============================================================================
# EVALUATION METRICS
# ============================================================================

METRICS = [
    'accuracy_top1',      # Primary metric
    'accuracy_top5',      # Secondary metric
    'mrap',              # UPSCALE metric (core contribution)
    'flops_reduction',   # FLOPs reduction percentage
    'params_reduction',  # Parameters reduction percentage
    'memory_mb',         # Memory usage in MB
    'inference_time_ms', # Inference time in milliseconds
    'speedup',          # Speedup factor
]

# ============================================================================
# EXPERIMENTAL RUNS
# ============================================================================

# Number of runs for statistical significance
NUM_RUNS = 5  # Multiple runs for t-test

# Confidence level for statistical tests
CONFIDENCE_LEVEL = 0.95  # p < 0.05

# ============================================================================
# DATA PATHS
# ============================================================================

# Dataset
DATASET = 'CIFAR-100'
DATASET_PATH = Path('./data')

# Results directories
EXPERIMENT_RESULTS_DIR = RESULTS_DIR / 'experiments'
EXPERIMENT_CHECKPOINTS_DIR = CHECKPOINTS_DIR / 'experiments'

# Create directories
EXPERIMENT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
EXPERIMENT_CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

# Result file paths
BASELINE_COMPARISON_RESULTS = EXPERIMENT_RESULTS_DIR / 'baseline_comparison.json'
ABLATION_STUDY_RESULTS = EXPERIMENT_RESULTS_DIR / 'ablation_study.json'
SCALING_ANALYSIS_RESULTS = EXPERIMENT_RESULTS_DIR / 'scaling_analysis.json'
MRAP_VERIFICATION_RESULTS = EXPERIMENT_RESULTS_DIR / 'mrap_verification.json'
STATISTICAL_SIGNIFICANCE_RESULTS = EXPERIMENT_RESULTS_DIR / 'statistical_significance.json'

# Figure paths (paper-ready)
FIGURES_DIR = EXPERIMENT_RESULTS_DIR / 'figures'
FIGURES_DIR.mkdir(exist_ok=True)

BASELINE_COMPARISON_FIGURE = FIGURES_DIR / 'baseline_comparison.png'
ABLATION_STUDY_FIGURE = FIGURES_DIR / 'ablation_study.png'
SCALING_ANALYSIS_FIGURE = FIGURES_DIR / 'scaling_analysis.png'
MRAP_IMPROVEMENT_FIGURE = FIGURES_DIR / 'mrap_improvement.png'

# Table paths (LaTeX format)
TABLES_DIR = EXPERIMENT_RESULTS_DIR / 'tables'
TABLES_DIR.mkdir(exist_ok=True)

BASELINE_COMPARISON_TABLE = TABLES_DIR / 'baseline_comparison.tex'
ABLATION_STUDY_TABLE = TABLES_DIR / 'ablation_study.tex'

# ============================================================================
# ABLATION STUDY CONFIGURATIONS
# ============================================================================

ABLATION_CONFIGS = {
    'full': {
        'name': 'Full Method',
        'lambda_proxy': 0.5,
        'lambda_saliency': 0.2,
        'temperature_annealing': True,
    },
    'no_proxy': {
        'name': 'Without Proxy Loss',
        'lambda_proxy': 0.0,  # Disable proxy loss
        'lambda_saliency': 0.2,
        'temperature_annealing': False,
    },
    'no_saliency': {
        'name': 'Without Saliency',
        'lambda_proxy': 0.5,
        'lambda_saliency': 0.0,  # Disable saliency
        'temperature_annealing': True,
    },
    'task_only': {
        'name': 'Task Loss Only',
        'lambda_proxy': 0.0,
        'lambda_saliency': 0.0,
        'temperature_annealing': False,
    },
}

# ============================================================================
# VISUALIZATION SETTINGS
# ============================================================================

VISUALIZATION_CONFIG = {
    'figure_size': (10, 6),
    'dpi': 300,  # Paper-ready resolution
    'font_size': 12,
    'legend_loc': 'best',
    'grid': True,
    'grid_alpha': 0.3,
    'line_width': 2,
    'marker_size': 8,
}

# ============================================================================
# EXPORT CONFIGURATION
# ============================================================================

def get_experiment_config() -> Dict[str, Any]:
    """Get complete experiment configuration.

    Returns:
        Dictionary with all configuration settings
    """
    return {
        'random_seed': RANDOM_SEED,
        'models': MODELS,
        'pruning_methods': PRUNING_METHODS,
        'pruning_ratios': PRUNING_RATIOS,
        'training_config': TRAINING_CONFIG,
        'metrics': METRICS,
        'num_runs': NUM_RUNS,
        'confidence_level': CONFIDENCE_LEVEL,
        'dataset': DATASET,
        'ablation_configs': ABLATION_CONFIGS,
        'visualization_config': VISUALIZATION_CONFIG,
    }


if __name__ == "__main__":
    # Print configuration summary
    print("=" * 60)
    print("UPSCALE-AWARE PRUNING EXPERIMENT CONFIGURATION")
    print("=" * 60)

    config = get_experiment_config()

    print(f"\nRandom Seed: {config['random_seed']}")
    print(f"Dataset: {config['dataset']}")
    print(f"Number of Runs: {config['num_runs']}")
    print(f"Confidence Level: {config['confidence_level']}")

    print(f"\nModels: {list(config['models'].keys())}")
    print(f"Pruning Methods: {list(config['pruning_methods'].keys())}")
    print(f"Pruning Ratios: {config['pruning_ratios']}")

    print(f"\nTraining Config:")
    for key, value in config['training_config'].items():
        print(f"  {key}: {value}")

    print(f"\nMetrics: {config['metrics']}")

    print(f"\nOutput Directories:")
    print(f"  Results: {EXPERIMENT_RESULTS_DIR}")
    print(f"  Checkpoints: {EXPERIMENT_CHECKPOINTS_DIR}")
    print(f"  Figures: {FIGURES_DIR}")
    print(f"  Tables: {TABLES_DIR}")

    print("\n" + "=" * 60)