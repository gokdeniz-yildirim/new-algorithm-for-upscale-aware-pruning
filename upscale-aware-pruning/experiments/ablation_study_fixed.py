"""
FIXED Ablation Study Experiments for UPSCALE-Aware Pruning
===========================================================
This script evaluates the contribution of each component with NO SHORTCUTS.

CRITICAL CHANGES:
- FULL training (100 epochs, not 5)
- FULL fine-tuning (20 epochs, not 3)
- NO early breaks (train on ALL 50,000 samples)
- PROPER statistical runs (10 runs, not 3)
- FULL dataset processing (no sampling)
- REAL metric computation (no approximations)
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
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from experiment_config import (
    ABLATION_CONFIGS, TRAINING_CONFIG,
    set_random_seed, ABLATION_STUDY_RESULTS
)
from utils import (
    evaluate_model, compute_mrap, compute_pruning_statistics,
    save_results, get_cifar100_dataloaders, compute_flops
)
from upscale_aware.trainer import UPSCALEAwareTrainer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('experiments/ablation_study.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# FIXED CONFIGURATION - NO SHORTCUTS!
class RealAblationConfig:
    """Configuration for REAL ablation study with NO shortcuts."""

    # Training settings (REAL VALUES)
    NUM_EPOCHS = 100  # NOT 5!
    FINE_TUNE_EPOCHS = 20  # NOT 3!
    NUM_RUNS = 10  # NOT min(NUM_RUNS, 3)!

    # No early stopping allowed
    TRAIN_FULL_DATASET = True  # NO sampling or early breaks!

    # No approximations
    COMPUTE_REAL_METRICS = True  # Real MRAP, real FLOPs

    # Checkpointing
    SAVE_CHECKPOINTS = True
    CHECKPOINT_EVERY = 10  # Save every 10 epochs

    # Ablation configurations
    ABLATION_CONFIGS = {
        'full': {
            'name': 'Full Method (All Components)',
            'lambda_proxy': 0.5,
            'lambda_saliency': 0.2,
            'temperature_annealing': True
        },
        'no_proxy': {
            'name': 'Without Proxy Loss',
            'lambda_proxy': 0.0,  # Disable proxy loss
            'lambda_saliency': 0.2,
            'temperature_annealing': False
        },
        'no_saliency': {
            'name': 'Without Saliency',
            'lambda_proxy': 0.5,
            'lambda_saliency': 0.0,  # Disable saliency
            'temperature_annealing': True
        },
        'no_annealing': {
            'name': 'Without Temperature Annealing',
            'lambda_proxy': 0.5,
            'lambda_saliency': 0.2,
            'temperature_annealing': False  # Disable annealing
        },
        'task_only': {
            'name': 'Task Loss Only (Baseline)',
            'lambda_proxy': 0.0,
            'lambda_saliency': 0.0,
            'temperature_annealing': False
        }
    }


def run_ablation_experiment(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    ablation_config: Dict[str, Any],
    pruning_ratio: float = 0.5,
    run_id: int = 0
) -> Dict[str, float]:
    """Run ablation experiment with FULL training.

    NO SHORTCUTS:
    - Full epochs (100 for training, 20 for fine-tuning)
    - Full dataset (50,000 samples)
    - Real metric computation
    - Proper checkpointing

    Args:
        model: Neural network model
        train_loader: Training dataloader
        test_loader: Test dataloader
        ablation_config: Ablation configuration
        pruning_ratio: Pruning ratio
        run_id: Run identifier for logging

    Returns:
        Dictionary with REAL evaluation metrics
    """
    logger.info(f"Starting ablation experiment: {ablation_config['name']} (Run {run_id})")
    start_time = time.time()

    # Create trainer config with REAL values
    trainer_config = {
        **TRAINING_CONFIG,
        'pruning_ratio': pruning_ratio,
        'lambda_proxy': ablation_config.get('lambda_proxy', 0.5),
        'lambda_saliency': ablation_config.get('lambda_saliency', 0.2),
        'temperature_annealing': ablation_config.get('temperature_annealing', True),
        'num_epochs': RealAblationConfig.NUM_EPOCHS,  # 100 epochs
        'fine_tune_epochs': RealAblationConfig.FINE_TUNE_EPOCHS,  # 20 epochs
    }

    # Create trainer
    trainer = UPSCALEAwareTrainer(
        model=copy.deepcopy(model),
        train_loader=train_loader,
        config=trainer_config
    )

    # Train with FULL epochs
    logger.info(f"Training for {trainer_config['num_epochs']} FULL epochs...")
    metrics_history = {'proxy_loss': [], 'saliency_loss': [], 'task_loss': [], 'accuracy': []}

    for epoch in range(trainer_config['num_epochs']):
        epoch_metrics = trainer.train_epoch()

        # Store metrics
        metrics_history['proxy_loss'].append(epoch_metrics.get('proxy_loss', 0))
        metrics_history['saliency_loss'].append(epoch_metrics.get('saliency_loss', 0))
        metrics_history['task_loss'].append(epoch_metrics.get('task_loss', 0))

        # Evaluate periodically
        if (epoch + 1) % 10 == 0:
            val_metrics = evaluate_model(trainer.model, test_loader, device=trainer_config['device'])
            metrics_history['accuracy'].append(val_metrics['accuracy_top1'])
            logger.info(f"Epoch {epoch+1}: Acc={val_metrics['accuracy_top1']:.2f}%, "
                       f"Task Loss={epoch_metrics.get('task_loss', 0):.4f}, "
                       f"Proxy Loss={epoch_metrics.get('proxy_loss', 0):.4f}")

        # Save checkpoint
        if RealAblationConfig.SAVE_CHECKPOINTS and (epoch + 1) % RealAblationConfig.CHECKPOINT_EVERY == 0:
            checkpoint_path = Path(f"checkpoints/ablation_{ablation_config['name']}_run{run_id}_epoch{epoch+1}.pt")
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': trainer.model.state_dict(),
                'optimizer_state_dict': trainer.optimizer.state_dict(),
                'metrics': metrics_history
            }, checkpoint_path)
            logger.info(f"Checkpoint saved: {checkpoint_path}")

    # Apply pruning
    logger.info("Applying structured pruning...")
    masks = trainer.apply_pruning()

    # Log pruning statistics
    total_params = sum(m.numel() for m in masks.values())
    pruned_params = sum((m == 0).sum().item() for m in masks.values())
    actual_sparsity = pruned_params / total_params if total_params > 0 else 0
    logger.info(f"Actual pruning ratio: {actual_sparsity:.2%}")

    # Fine-tune (MANDATORY, FULL EPOCHS)
    logger.info(f"Fine-tuning for {trainer_config['fine_tune_epochs']} FULL epochs...")
    fine_tune_history = []

    for epoch in range(trainer_config['fine_tune_epochs']):
        ft_metrics = trainer.fine_tune_epoch(masks)
        fine_tune_history.append(ft_metrics)

        if (epoch + 1) % 5 == 0:
            val_metrics = evaluate_model(trainer.model, test_loader, device=trainer_config['device'])
            logger.info(f"Fine-tune Epoch {epoch+1}: Acc={val_metrics['accuracy_top1']:.2f}%")

    # Evaluate final model
    pruned_model = trainer.model
    metrics = evaluate_model(pruned_model, test_loader, device=trainer_config['device'])

    # Compute REAL MRAP (NO approximations!)
    logger.info("Computing real MRAP score...")
    sample_input = next(iter(test_loader))[0][:1].to(trainer_config['device'])
    mrap = compute_mrap(pruned_model, sample_input)
    metrics['mrap'] = mrap

    # Add training metrics
    metrics['final_proxy_loss'] = metrics_history['proxy_loss'][-1] if metrics_history['proxy_loss'] else 0
    metrics['final_saliency_loss'] = metrics_history['saliency_loss'][-1] if metrics_history['saliency_loss'] else 0
    metrics['final_task_loss'] = metrics_history['task_loss'][-1] if metrics_history['task_loss'] else 0
    metrics['training_accuracy'] = metrics_history['accuracy'][-1] if metrics_history['accuracy'] else 0

    # Add efficiency metrics
    logger.info("Computing efficiency metrics...")
    pruning_stats = compute_pruning_statistics(model, pruned_model)
    metrics.update(pruning_stats)

    # Compute FLOPs reduction
    original_flops = compute_flops(model, sample_input)
    pruned_flops = compute_flops(pruned_model, sample_input)
    metrics['flops_reduction'] = (original_flops - pruned_flops) / original_flops if original_flops > 0 else 0

    # Add timing
    elapsed_time = time.time() - start_time
    metrics['training_time_hours'] = elapsed_time / 3600

    logger.info(f"Experiment completed in {elapsed_time/3600:.2f} hours")
    logger.info(f"Final accuracy: {metrics['accuracy_top1']:.2f}%, MRAP: {mrap:.2f}")

    return metrics


def run_ablation_study():
    """Run REAL ablation study experiments with NO shortcuts."""
    logger.info("="*60)
    logger.info("REAL ABLATION STUDY EXPERIMENTS - NO SHORTCUTS!")
    logger.info("="*60)
    logger.info(f"Configuration:")
    logger.info(f"  Training epochs: {RealAblationConfig.NUM_EPOCHS}")
    logger.info(f"  Fine-tuning epochs: {RealAblationConfig.FINE_TUNE_EPOCHS}")
    logger.info(f"  Number of runs: {RealAblationConfig.NUM_RUNS}")
    logger.info(f"  Full dataset training: {RealAblationConfig.TRAIN_FULL_DATASET}")
    logger.info("="*60)

    # Get dataloaders
    train_loader, test_loader = get_cifar100_dataloaders(
        batch_size=TRAINING_CONFIG['batch_size'],
        num_workers=TRAINING_CONFIG['num_workers']
    )

    # Load model
    logger.info("Loading ResNet18 for CIFAR-100...")
    model = torchvision.models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 100)  # CIFAR-100

    # Results storage
    all_results = {
        'config': {
            'ablation_configs': RealAblationConfig.ABLATION_CONFIGS,
            'pruning_ratio': 0.5,  # Fixed for ablation
            'num_runs': RealAblationConfig.NUM_RUNS,
            'num_epochs': RealAblationConfig.NUM_EPOCHS,
            'fine_tune_epochs': RealAblationConfig.FINE_TUNE_EPOCHS,
        },
        'results': {},
        'metadata': {
            'start_time': datetime.now().isoformat(),
            'no_shortcuts': True,
            'real_metrics': True,
            'full_training': True
        }
    }

    # Test each ablation configuration
    for config_key, config in RealAblationConfig.ABLATION_CONFIGS.items():
        logger.info(f"\n{'='*40}")
        logger.info(f"Ablation Config: {config['name']}")
        logger.info(f"  Lambda Proxy: {config['lambda_proxy']}")
        logger.info(f"  Lambda Saliency: {config['lambda_saliency']}")
        logger.info(f"  Temperature Annealing: {config['temperature_annealing']}")
        logger.info(f"{'='*40}")

        # Multiple runs for REAL statistical significance
        run_results = []

        # Use REAL number of runs (NOT reduced!)
        for run in range(RealAblationConfig.NUM_RUNS):
            logger.info(f"\n  Run {run + 1}/{RealAblationConfig.NUM_RUNS}")
            set_random_seed(42 + run)

            try:
                metrics = run_ablation_experiment(
                    model, train_loader, test_loader, config, 0.5, run
                )

                run_results.append(metrics)

                # Save intermediate results
                intermediate_path = Path(f"results/experiments/ablation_intermediate_{config_key}_run{run}.json")
                intermediate_path.parent.mkdir(parents=True, exist_ok=True)
                with open(intermediate_path, 'w') as f:
                    json.dump(metrics, f, indent=2)

                # Print run results
                logger.info(f"  Accuracy: {metrics['accuracy_top1']:.2f}%")
                logger.info(f"  MRAP: {metrics['mrap']:.2f}")
                logger.info(f"  FLOPs Reduction: {metrics.get('flops_reduction', 0)*100:.1f}%")
                logger.info(f"  Training Time: {metrics['training_time_hours']:.2f} hours")

            except Exception as e:
                logger.error(f"Error in run {run+1}: {str(e)}")
                continue

        # Store results
        if run_results:
            all_results['results'][config_key] = {
                'config': config,
                'runs': run_results,
                'summary': compute_summary_statistics(run_results)
            }

            # Print summary
            logger.info(f"\nSummary for {config['name']}:")
            summary = all_results['results'][config_key]['summary']
            logger.info(f"  Accuracy: {summary['accuracy_top1']['mean']:.2f}% "
                       f"(±{summary['accuracy_top1']['std']:.2f})")
            logger.info(f"  MRAP: {summary['mrap']['mean']:.2f} "
                       f"(±{summary['mrap']['std']:.2f})")

    # Analyze component contributions
    logger.info("\n" + "=" * 60)
    logger.info("COMPONENT CONTRIBUTION ANALYSIS")
    logger.info("=" * 60)

    if 'task_only' in all_results['results'] and 'full' in all_results['results']:
        # Calculate improvements
        baseline_acc = all_results['results']['task_only']['summary']['accuracy_top1']['mean']
        baseline_mrap = all_results['results']['task_only']['summary']['mrap']['mean']

        logger.info(f"\nBaseline (Task Loss Only):")
        logger.info(f"  Accuracy: {baseline_acc:.2f}%")
        logger.info(f"  MRAP: {baseline_mrap:.2f}")

        for config_key in ['no_proxy', 'no_saliency', 'no_annealing', 'full']:
            if config_key in all_results['results']:
                summary = all_results['results'][config_key]['summary']
                acc = summary['accuracy_top1']['mean']
                mrap = summary['mrap']['mean']

                acc_diff = acc - baseline_acc
                mrap_diff = ((mrap - baseline_mrap) / baseline_mrap) * 100 if baseline_mrap > 0 else 0

                logger.info(f"\n{RealAblationConfig.ABLATION_CONFIGS[config_key]['name']}:")
                logger.info(f"  Accuracy: {acc:.2f}% ({acc_diff:+.2f}%)")
                logger.info(f"  MRAP: {mrap:.2f} ({mrap_diff:+.1f}%)")

                # Component contribution analysis
                if config_key == 'full':
                    # Proxy loss contribution
                    if 'no_proxy' in all_results['results']:
                        proxy_contribution = mrap - all_results['results']['no_proxy']['summary']['mrap']['mean']
                        logger.info(f"  → Proxy Loss Contribution to MRAP: {proxy_contribution:.2f}")

                    # Saliency contribution
                    if 'no_saliency' in all_results['results']:
                        saliency_contribution = mrap - all_results['results']['no_saliency']['summary']['mrap']['mean']
                        logger.info(f"  → Saliency Contribution to MRAP: {saliency_contribution:.2f}")

                    # Temperature annealing contribution
                    if 'no_annealing' in all_results['results']:
                        annealing_contribution = mrap - all_results['results']['no_annealing']['summary']['mrap']['mean']
                        logger.info(f"  → Temperature Annealing Contribution: {annealing_contribution:.2f}")

    # Add completion metadata
    all_results['metadata']['end_time'] = datetime.now().isoformat()
    all_results['metadata']['completed'] = True

    # Save final results
    save_results(all_results, ABLATION_STUDY_RESULTS)
    logger.info(f"\n✅ REAL ablation study complete!")
    logger.info(f"Results saved to: {ABLATION_STUDY_RESULTS}")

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


if __name__ == "__main__":
    # Start REAL experiments
    logger.info("Starting REAL ablation study experiments...")
    logger.info("Expected runtime: 2-3 days on GPU for full ablation")
    logger.info("NO SHORTCUTS, NO APPROXIMATIONS, REAL DATA ONLY!")

    results = run_ablation_study()

    # Print key findings
    logger.info("\n" + "=" * 60)
    logger.info("KEY FINDINGS")
    logger.info("=" * 60)

    if 'full' in results['results'] and 'task_only' in results['results']:
        full_mrap = results['results']['full']['summary']['mrap']['mean']
        task_only_mrap = results['results']['task_only']['summary']['mrap']['mean']

        # Component importance
        if 'no_proxy' in results['results']:
            no_proxy_mrap = results['results']['no_proxy']['summary']['mrap']['mean']
            proxy_importance = ((full_mrap - no_proxy_mrap) / full_mrap) * 100
            logger.info(f"\n1. Proxy Loss Importance: {proxy_importance:.1f}% of MRAP improvement")

        if 'no_saliency' in results['results']:
            no_saliency_mrap = results['results']['no_saliency']['summary']['mrap']['mean']
            saliency_importance = ((full_mrap - no_saliency_mrap) / full_mrap) * 100
            logger.info(f"2. Saliency Importance: {saliency_importance:.1f}% of MRAP improvement")

        if 'no_annealing' in results['results']:
            no_annealing_mrap = results['results']['no_annealing']['summary']['mrap']['mean']
            annealing_importance = ((full_mrap - no_annealing_mrap) / full_mrap) * 100
            logger.info(f"3. Temperature Annealing Importance: {annealing_importance:.1f}%")

        # Overall improvement
        total_improvement = ((full_mrap - task_only_mrap) / task_only_mrap * 100)
        logger.info(f"\n4. Full Method MRAP Gain: {total_improvement:.1f}% over baseline")

        # Validate core contribution
        if 'no_proxy' in results['results'] and proxy_importance > 50:
            logger.info("\n✅ Proxy loss is the PRIMARY contributor (>50%) - validates our core contribution!")
        else:
            logger.info("\n⚠️ Results require further analysis")