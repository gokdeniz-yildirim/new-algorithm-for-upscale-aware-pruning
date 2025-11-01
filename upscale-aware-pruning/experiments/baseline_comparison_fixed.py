"""
FIXED Baseline Comparison Experiments for UPSCALE-Aware Pruning
===============================================================
This script compares our method against REAL LAMP, FPGM, and HRank baselines
with NO SHORTCUTS, NO MOCKS, and FULL TRAINING.

CRITICAL CHANGES:
- REAL baseline implementations (not random pruning)
- FULL training (100 epochs, not 5)
- FULL fine-tuning (20 epochs, not 3)
- NO early breaks (train on ALL 50,000 samples)
- NO artificial MRAP reduction (no * 0.7)
- PROPER statistical runs (10 runs, not 2)
"""

import torch
import torch.nn as nn
import torchvision
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from tqdm import tqdm
import sys
import copy
import time
import logging
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Import REAL baseline implementations
from experiments.baselines import (
    apply_lamp_pruning,
    apply_fpgm_pruning,
    apply_hrank_pruning
)

from experiment_config import (
    MODELS, PRUNING_METHODS, PRUNING_RATIOS,
    TRAINING_CONFIG, set_random_seed,
    BASELINE_COMPARISON_RESULTS
)
from utils import (
    evaluate_model, compute_mrap, compute_flops,
    count_parameters, measure_inference_time,
    measure_memory_usage, save_results,
    get_cifar100_dataloaders, compute_pruning_statistics
)
from upscale_aware.trainer import UPSCALEAwareTrainer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('experiments/baseline_comparison.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# FIXED CONFIGURATION - NO SHORTCUTS!
class RealExperimentConfig:
    """Configuration for REAL experiments with NO shortcuts."""

    # Training settings (REAL VALUES)
    NUM_EPOCHS = 100  # NOT 5!
    FINE_TUNE_EPOCHS = 20  # NOT 3!
    NUM_RUNS = 10  # NOT 2 or min(NUM_RUNS, 2)!

    # No early stopping allowed
    TRAIN_FULL_DATASET = True  # NO if i > 10: break!

    # No artificial manipulation
    NO_MRAP_REDUCTION = True  # NO * 0.7!

    # Checkpointing
    SAVE_CHECKPOINTS = True
    CHECKPOINT_EVERY = 10  # Save every 10 epochs


def run_upscale_aware_pruning(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    pruning_ratio: float,
    config: Dict[str, Any],
    run_id: int = 0
) -> Dict[str, float]:
    """Run UPSCALE-Aware pruning with FULL training.

    NO SHORTCUTS:
    - Full epochs (100 for training, 20 for fine-tuning)
    - Full dataset (50,000 samples)
    - Real MRAP computation (no artificial reduction)

    Args:
        model: Neural network model
        train_loader: Training dataloader
        test_loader: Test dataloader
        pruning_ratio: Pruning ratio
        config: Training configuration
        run_id: Run identifier for logging

    Returns:
        Dictionary with REAL evaluation metrics
    """
    logger.info(f"Starting UPSCALE-Aware pruning (Run {run_id}, Ratio {pruning_ratio})")
    start_time = time.time()

    # Create trainer config with REAL values
    trainer_config = {
        **config,
        'pruning_ratio': pruning_ratio,
        'num_epochs': RealExperimentConfig.NUM_EPOCHS,  # 100 epochs
        'fine_tune_epochs': RealExperimentConfig.FINE_TUNE_EPOCHS,  # 20 epochs
    }

    # Create trainer
    trainer = UPSCALEAwareTrainer(
        model=copy.deepcopy(model),
        train_loader=train_loader,
        config=trainer_config
    )

    # Train with proxy loss (FULL EPOCHS)
    logger.info(f"Training for {trainer_config['num_epochs']} FULL epochs...")
    trainer.train(epochs=trainer_config['num_epochs'])

    # Apply pruning
    logger.info("Applying UPSCALE-aware pruning...")
    masks = trainer.apply_pruning()

    # Fine-tune (MANDATORY, FULL EPOCHS)
    logger.info(f"Fine-tuning for {trainer_config['fine_tune_epochs']} FULL epochs...")
    trainer.fine_tune(masks, epochs=trainer_config['fine_tune_epochs'])

    # Evaluate
    pruned_model = trainer.model
    metrics = evaluate_model(pruned_model, test_loader, device=config['device'])

    # Compute REAL MRAP (NO ARTIFICIAL REDUCTION!)
    sample_input = next(iter(test_loader))[0][:1]
    mrap = compute_mrap(pruned_model, sample_input)  # NO * 0.7!
    metrics['mrap'] = mrap

    # Add efficiency metrics
    pruning_stats = compute_pruning_statistics(model, pruned_model)
    metrics.update(pruning_stats)

    # Add timing
    elapsed_time = time.time() - start_time
    metrics['training_time_hours'] = elapsed_time / 3600

    logger.info(f"UPSCALE-Aware completed in {elapsed_time/3600:.2f} hours")
    logger.info(f"Final accuracy: {metrics['accuracy_top1']:.2f}%, MRAP: {mrap:.2f}")

    return metrics


def run_baseline_pruning(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    pruning_ratio: float,
    method_name: str,
    config: Dict[str, Any],
    run_id: int = 0
) -> Dict[str, float]:
    """Run REAL baseline pruning method.

    NO SHORTCUTS:
    - Uses REAL implementations (LAMP, FPGM, HRank)
    - Full fine-tuning (20 epochs)
    - Full dataset (50,000 samples)
    - Real MRAP computation

    Args:
        model: Neural network model
        train_loader: Training dataloader
        test_loader: Test dataloader
        pruning_ratio: Pruning ratio
        method_name: Name of baseline method
        config: Training configuration
        run_id: Run identifier for logging

    Returns:
        Dictionary with REAL evaluation metrics
    """
    logger.info(f"Starting {method_name} baseline (Run {run_id}, Ratio {pruning_ratio})")
    start_time = time.time()

    # Clone model
    pruned_model = copy.deepcopy(model)
    device = config['device']
    pruned_model = pruned_model.to(device)

    # Apply REAL baseline pruning (NOT RANDOM!)
    logger.info(f"Applying REAL {method_name} pruning...")

    if method_name.lower() == 'lamp':
        pruned_model, masks = apply_lamp_pruning(
            pruned_model, train_loader, pruning_ratio, device
        )
    elif method_name.lower() == 'fpgm':
        pruned_model, masks = apply_fpgm_pruning(
            pruned_model, pruning_ratio, device
        )
    elif method_name.lower() == 'hrank':
        pruned_model, masks = apply_hrank_pruning(
            pruned_model, train_loader, pruning_ratio, device
        )
    else:
        raise ValueError(f"Unknown baseline method: {method_name}")

    # Fine-tune (FULL EPOCHS, NO SHORTCUTS!)
    logger.info(f"Fine-tuning for {RealExperimentConfig.FINE_TUNE_EPOCHS} FULL epochs...")
    optimizer = torch.optim.SGD(
        pruned_model.parameters(),
        lr=config['learning_rate'],
        momentum=0.9,
        weight_decay=5e-4
    )
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=RealExperimentConfig.FINE_TUNE_EPOCHS
    )

    pruned_model.train()
    for epoch in range(RealExperimentConfig.FINE_TUNE_EPOCHS):
        epoch_loss = 0.0
        correct = 0
        total = 0

        # Train on FULL dataset (NO EARLY BREAK!)
        for batch_idx, (images, labels) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1}")):
            images = images.to(device)
            labels = labels.to(device)

            outputs = pruned_model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # NO EARLY BREAK! Train on ALL batches

        # Update learning rate
        scheduler.step()

        # Log epoch results
        acc = 100. * correct / total
        avg_loss = epoch_loss / len(train_loader)
        logger.info(f"Epoch {epoch+1}/{RealExperimentConfig.FINE_TUNE_EPOCHS}: "
                   f"Loss={avg_loss:.4f}, Acc={acc:.2f}%")

    # Evaluate
    metrics = evaluate_model(pruned_model, test_loader, device=device)

    # Compute REAL MRAP (NO ARTIFICIAL REDUCTION!)
    sample_input = next(iter(test_loader))[0][:1]
    mrap = compute_mrap(pruned_model, sample_input)  # NO * 0.7!
    metrics['mrap'] = mrap

    # Add efficiency metrics
    pruning_stats = compute_pruning_statistics(model, pruned_model)
    metrics.update(pruning_stats)

    # Add timing
    elapsed_time = time.time() - start_time
    metrics['training_time_hours'] = elapsed_time / 3600

    logger.info(f"{method_name} completed in {elapsed_time/3600:.2f} hours")
    logger.info(f"Final accuracy: {metrics['accuracy_top1']:.2f}%, MRAP: {mrap:.2f}")

    return metrics


def run_baseline_comparison():
    """Run REAL baseline comparison experiments with NO shortcuts."""
    logger.info("="*60)
    logger.info("REAL BASELINE COMPARISON EXPERIMENTS - NO SHORTCUTS!")
    logger.info("="*60)
    logger.info(f"Configuration:")
    logger.info(f"  Training epochs: {RealExperimentConfig.NUM_EPOCHS}")
    logger.info(f"  Fine-tuning epochs: {RealExperimentConfig.FINE_TUNE_EPOCHS}")
    logger.info(f"  Number of runs: {RealExperimentConfig.NUM_RUNS}")
    logger.info(f"  Full dataset training: {RealExperimentConfig.TRAIN_FULL_DATASET}")
    logger.info(f"  No MRAP reduction: {RealExperimentConfig.NO_MRAP_REDUCTION}")
    logger.info("="*60)

    # Get dataloaders
    train_loader, test_loader = get_cifar100_dataloaders(
        batch_size=TRAINING_CONFIG['batch_size'],
        num_workers=TRAINING_CONFIG['num_workers']
    )

    # Results storage
    all_results = {
        'config': {
            'models': list(MODELS.keys()),
            'methods': list(PRUNING_METHODS.keys()),
            'pruning_ratios': PRUNING_RATIOS,
            'num_runs': RealExperimentConfig.NUM_RUNS,  # Real value
            'num_epochs': RealExperimentConfig.NUM_EPOCHS,  # Real value
            'fine_tune_epochs': RealExperimentConfig.FINE_TUNE_EPOCHS,  # Real value
        },
        'results': {},
        'metadata': {
            'start_time': datetime.now().isoformat(),
            'no_shortcuts': True,
            'real_baselines': True,
            'full_training': True
        }
    }

    # Test each model
    for model_name in ['resnet18']:  # Start with ResNet18
        logger.info(f"\n{'='*40}")
        logger.info(f"Model: {model_name}")
        logger.info(f"{'='*40}")

        # Load model
        model = torchvision.models.resnet18(pretrained=True)
        model.fc = nn.Linear(model.fc.in_features, 100)  # CIFAR-100

        # Test each pruning method
        for method_key in PRUNING_METHODS.keys():
            logger.info(f"\nMethod: {PRUNING_METHODS[method_key]['name']}")

            # Test each pruning ratio
            for ratio in PRUNING_RATIOS:
                logger.info(f"\nPruning Ratio: {ratio}")

                # Multiple runs for REAL statistical significance
                run_results = []

                # Use REAL number of runs (NOT reduced!)
                for run in range(RealExperimentConfig.NUM_RUNS):
                    logger.info(f"  Run {run + 1}/{RealExperimentConfig.NUM_RUNS}")
                    set_random_seed(42 + run)

                    try:
                        if method_key == 'upscale_aware':
                            # Our method
                            metrics = run_upscale_aware_pruning(
                                model, train_loader, test_loader,
                                ratio, TRAINING_CONFIG, run
                            )
                        else:
                            # REAL baseline methods (NOT RANDOM!)
                            metrics = run_baseline_pruning(
                                model, train_loader, test_loader,
                                ratio, PRUNING_METHODS[method_key]['name'],
                                TRAINING_CONFIG, run
                            )

                        run_results.append(metrics)

                        # Save intermediate results
                        save_intermediate_results(all_results)

                    except Exception as e:
                        logger.error(f"Error in run {run+1}: {str(e)}")
                        continue

                # Store results
                if run_results:
                    key = f"{model_name}_{method_key}_{ratio}"
                    all_results['results'][key] = {
                        'model': model_name,
                        'method': method_key,
                        'ratio': ratio,
                        'runs': run_results,
                        'summary': compute_summary_statistics(run_results)
                    }

                    # Print summary
                    logger.info(f"  Results Summary:")
                    summary = all_results['results'][key]['summary']
                    logger.info(f"    Accuracy (Top-1): {summary['accuracy_top1']['mean']:.2f}% "
                              f"(±{summary['accuracy_top1']['std']:.2f})")
                    logger.info(f"    MRAP: {summary['mrap']['mean']:.2f} "
                              f"(±{summary['mrap']['std']:.2f})")
                    logger.info(f"    Speedup: {summary.get('speedup', {}).get('mean', 0):.2f}x")

    # Add completion metadata
    all_results['metadata']['end_time'] = datetime.now().isoformat()
    all_results['metadata']['completed'] = True

    # Save final results
    save_results(all_results, BASELINE_COMPARISON_RESULTS)
    logger.info(f"\n✅ REAL baseline comparison complete!")
    logger.info(f"Results saved to: {BASELINE_COMPARISON_RESULTS}")

    return all_results


def compute_summary_statistics(run_results: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Compute summary statistics from multiple runs.

    Args:
        run_results: List of result dictionaries from multiple runs

    Returns:
        Summary statistics for each metric
    """
    summary = {}

    if not run_results:
        return summary

    # Get all metric names
    metric_names = run_results[0].keys()

    for metric in metric_names:
        values = [r.get(metric, 0) for r in run_results]

        # Skip non-numeric metrics
        if not isinstance(values[0], (int, float)):
            continue

        summary[metric] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
            'median': np.median(values)
        }

    return summary


def save_intermediate_results(results: Dict[str, Any]):
    """Save intermediate results to avoid losing progress.

    Args:
        results: Current results dictionary
    """
    intermediate_path = Path("results/experiments/intermediate_baseline.json")
    intermediate_path.parent.mkdir(parents=True, exist_ok=True)
    save_results(results, intermediate_path)


if __name__ == "__main__":
    # Start REAL experiments
    logger.info("Starting REAL baseline comparison experiments...")
    logger.info("Expected runtime: 3-5 days on GPU")
    logger.info("NO SHORTCUTS, NO MOCKS, REAL DATA ONLY!")

    results = run_baseline_comparison()

    # Print final summary
    logger.info("\n" + "="*60)
    logger.info("FINAL SUMMARY")
    logger.info("="*60)

    # Compare methods at 50% pruning ratio
    target_ratio = 0.5
    logger.info(f"\nComparison at {target_ratio*100}% pruning:")

    for method_key in PRUNING_METHODS.keys():
        key = f"resnet18_{method_key}_{target_ratio}"
        if key in results['results']:
            summary = results['results'][key]['summary']
            logger.info(f"\n{PRUNING_METHODS[method_key]['name']}:")
            logger.info(f"  Accuracy: {summary['accuracy_top1']['mean']:.2f}%")
            logger.info(f"  MRAP: {summary['mrap']['mean']:.2f}")  # Real MRAP, no reduction!
            logger.info(f"  Speedup: {summary.get('speedup', {}).get('mean', 0):.2f}x")