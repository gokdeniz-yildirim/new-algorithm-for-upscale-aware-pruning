"""
Utility functions for UPSCALE-Aware Pruning experiments.

This module provides helper functions for model evaluation, metric computation,
result saving, and statistical analysis.
"""

import torch
import torch.nn as nn
import numpy as np
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from tqdm import tqdm
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from upscale_aware.validation import compute_actual_upscale_mrap


# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================

def evaluate_model(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    criterion: nn.Module = nn.CrossEntropyLoss(),
    device: str = 'cuda'
) -> Dict[str, float]:
    """Evaluate model performance on dataset.

    Args:
        model: Neural network model
        dataloader: Data loader for evaluation
        criterion: Loss criterion
        device: Device to use

    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    model = model.to(device)

    total_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Metrics
            total_loss += loss.item()

            # Top-1 accuracy
            _, predicted = torch.max(outputs, 1)
            correct_top1 += (predicted == labels).sum().item()

            # Top-5 accuracy
            _, top5_pred = outputs.topk(5, dim=1, largest=True, sorted=True)
            correct_top5 += top5_pred.eq(labels.view(-1, 1).expand_as(top5_pred)).sum().item()

            total += labels.size(0)

    # Calculate metrics
    metrics = {
        'loss': total_loss / len(dataloader),
        'accuracy_top1': 100.0 * correct_top1 / total,
        'accuracy_top5': 100.0 * correct_top5 / total,
    }

    return metrics


def compute_mrap(
    model: nn.Module,
    sample_input: torch.Tensor,
    mask: Optional[torch.Tensor] = None
) -> float:
    """Compute MRAP (Maximum Reorder Acyclic Path) for model.

    Args:
        model: Neural network model
        sample_input: Sample input for tracing
        mask: Optional pruning mask

    Returns:
        MRAP value
    """
    try:
        # Use UPSCALE's MRAP computation
        # Extract consumer connections
        from upscale_aware.utils import extract_consumer_connections

        A = extract_consumer_connections(model, sample_input)

        # Compute MRAP
        if mask is not None:
            mrap = compute_actual_upscale_mrap(model, sample_input, mask, A)
        else:
            # No pruning - full MRAP
            mrap = A.shape[1]  # All channels active

        return float(mrap)
    except Exception as e:
        print(f"Warning: MRAP computation failed: {e}")
        return 0.0


def compute_flops(
    model: nn.Module,
    input_size: Tuple[int, int, int] = (3, 224, 224)
) -> int:
    """Compute FLOPs for model.

    Args:
        model: Neural network model
        input_size: Input size (C, H, W)

    Returns:
        Number of FLOPs
    """
    try:
        from thop import profile

        device = next(model.parameters()).device
        input_tensor = torch.randn(1, *input_size).to(device)

        flops, params = profile(model, inputs=(input_tensor,), verbose=False)
        return int(flops)
    except ImportError:
        print("Warning: thop not installed, FLOPs computation skipped")
        return 0
    except Exception as e:
        print(f"Warning: FLOPs computation failed: {e}")
        return 0


def count_parameters(model: nn.Module, count_zeros: bool = False) -> int:
    """Count number of parameters in model.

    Args:
        model: Neural network model
        count_zeros: Whether to count zero parameters

    Returns:
        Number of parameters
    """
    if count_zeros:
        return sum(p.numel() for p in model.parameters())
    else:
        return sum((p != 0).sum().item() for p in model.parameters())


def measure_inference_time(
    model: nn.Module,
    input_size: Tuple[int, int, int] = (3, 224, 224),
    num_runs: int = 100,
    device: str = 'cuda'
) -> float:
    """Measure average inference time.

    Args:
        model: Neural network model
        input_size: Input size (C, H, W)
        num_runs: Number of runs to average
        device: Device to use

    Returns:
        Average inference time in milliseconds
    """
    model.eval()
    model = model.to(device)

    # Warm-up
    dummy_input = torch.randn(1, *input_size).to(device)
    for _ in range(10):
        _ = model(dummy_input)

    # Measure
    if device == 'cuda':
        torch.cuda.synchronize()

    start_time = time.time()
    for _ in range(num_runs):
        _ = model(dummy_input)

    if device == 'cuda':
        torch.cuda.synchronize()

    end_time = time.time()
    avg_time = (end_time - start_time) / num_runs * 1000  # Convert to ms

    return avg_time


def measure_memory_usage(
    model: nn.Module,
    input_size: Tuple[int, int, int] = (3, 224, 224),
    device: str = 'cuda'
) -> float:
    """Measure memory usage of model.

    Args:
        model: Neural network model
        input_size: Input size (C, H, W)
        device: Device to use

    Returns:
        Memory usage in MB
    """
    if device == 'cuda' and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

        model = model.to(device)
        dummy_input = torch.randn(1, *input_size).to(device)

        # Forward pass
        _ = model(dummy_input)

        # Get peak memory
        memory_bytes = torch.cuda.max_memory_allocated()
        memory_mb = memory_bytes / (1024 * 1024)

        return memory_mb
    else:
        # Estimate from parameters for CPU
        param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        memory_mb = param_bytes / (1024 * 1024)
        return memory_mb


# ============================================================================
# RESULT MANAGEMENT
# ============================================================================

def save_results(results: Dict[str, Any], filepath: Path):
    """Save experimental results to JSON file.

    Args:
        results: Results dictionary
        filepath: Path to save file
    """
    # Convert numpy arrays to lists
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {key: convert_numpy(val) for key, val in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(item) for item in obj]
        return obj

    results = convert_numpy(results)

    # Save to JSON
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to: {filepath}")


def load_results(filepath: Path) -> Dict[str, Any]:
    """Load experimental results from JSON file.

    Args:
        filepath: Path to results file

    Returns:
        Results dictionary
    """
    with open(filepath, 'r') as f:
        results = json.load(f)
    return results


# ============================================================================
# STATISTICAL ANALYSIS
# ============================================================================

def compute_statistics(values: List[float]) -> Dict[str, float]:
    """Compute statistics for a list of values.

    Args:
        values: List of values

    Returns:
        Dictionary with statistics
    """
    if not values:
        return {'mean': 0, 'std': 0, 'min': 0, 'max': 0}

    return {
        'mean': float(np.mean(values)),
        'std': float(np.std(values)),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
        'median': float(np.median(values)),
    }


def perform_t_test(
    values1: List[float],
    values2: List[float]
) -> Tuple[float, float]:
    """Perform t-test between two sets of values.

    Args:
        values1: First set of values
        values2: Second set of values

    Returns:
        Tuple of (t-statistic, p-value)
    """
    from scipy import stats

    if len(values1) < 2 or len(values2) < 2:
        return 0.0, 1.0

    t_stat, p_value = stats.ttest_ind(values1, values2)
    return float(t_stat), float(p_value)


# ============================================================================
# PRUNING HELPERS
# ============================================================================

def apply_pruning_mask(model: nn.Module, masks: Dict[str, torch.Tensor]):
    """Apply pruning masks to model.

    Args:
        model: Neural network model
        masks: Dictionary of pruning masks
    """
    for name, module in model.named_modules():
        if name in masks:
            mask = masks[name]

            # Apply mask to conv layers
            if isinstance(module, nn.Conv2d):
                # Prune output channels
                module.weight.data *= mask.view(-1, 1, 1, 1)
                if module.bias is not None:
                    module.bias.data *= mask

            # Apply mask to batch norm layers
            elif isinstance(module, nn.BatchNorm2d):
                module.weight.data *= mask
                module.bias.data *= mask
                module.running_mean *= mask
                module.running_var *= mask


def compute_pruning_statistics(
    original_model: nn.Module,
    pruned_model: nn.Module,
    input_size: Tuple[int, int, int] = (3, 224, 224)
) -> Dict[str, float]:
    """Compute pruning statistics.

    Args:
        original_model: Original model
        pruned_model: Pruned model
        input_size: Input size

    Returns:
        Dictionary with pruning statistics
    """
    # Count parameters
    original_params = count_parameters(original_model)
    pruned_params = count_parameters(pruned_model)
    param_reduction = (1 - pruned_params / original_params) * 100

    # Compute FLOPs
    original_flops = compute_flops(original_model, input_size)
    pruned_flops = compute_flops(pruned_model, input_size)
    flops_reduction = (1 - pruned_flops / original_flops) * 100 if original_flops > 0 else 0

    # Measure inference time
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    original_time = measure_inference_time(original_model, input_size, device=device)
    pruned_time = measure_inference_time(pruned_model, input_size, device=device)
    speedup = original_time / pruned_time if pruned_time > 0 else 1.0

    return {
        'original_params': original_params,
        'pruned_params': pruned_params,
        'params_reduction': param_reduction,
        'original_flops': original_flops,
        'pruned_flops': pruned_flops,
        'flops_reduction': flops_reduction,
        'original_time_ms': original_time,
        'pruned_time_ms': pruned_time,
        'speedup': speedup,
    }


# ============================================================================
# DATA LOADING
# ============================================================================

def get_cifar100_dataloaders(
    batch_size: int = 128,
    num_workers: int = 4,
    data_path: str = './data'
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """Get CIFAR-100 dataloaders.

    Args:
        batch_size: Batch size
        num_workers: Number of workers
        data_path: Path to data directory

    Returns:
        Tuple of (train_loader, test_loader)
    """
    from torchvision import datasets, transforms

    # Data transforms
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.Resize(224),  # ResNet input size
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
    ])

    transform_test = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
    ])

    # Datasets
    train_dataset = datasets.CIFAR100(
        root=data_path,
        train=True,
        transform=transform_train,
        download=True
    )

    test_dataset = datasets.CIFAR100(
        root=data_path,
        train=False,
        transform=transform_test,
        download=True
    )

    # Dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader


# ============================================================================
# EXPORT FUNCTIONS
# ============================================================================

__all__ = [
    'evaluate_model',
    'compute_mrap',
    'compute_flops',
    'count_parameters',
    'measure_inference_time',
    'measure_memory_usage',
    'save_results',
    'load_results',
    'compute_statistics',
    'perform_t_test',
    'apply_pruning_mask',
    'compute_pruning_statistics',
    'get_cifar100_dataloaders',
]