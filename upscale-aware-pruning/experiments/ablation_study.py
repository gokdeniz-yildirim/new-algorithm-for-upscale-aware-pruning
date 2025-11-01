"""
Ablation study experiments for UPSCALE-Aware Pruning.

This script evaluates the contribution of each component:
- Proxy loss (core contribution)
- Saliency loss
- Temperature annealing
"""

import torch
import torch.nn as nn
import torchvision
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
import sys
import copy

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from experiment_config import (
    ABLATION_CONFIGS, TRAINING_CONFIG, NUM_RUNS,
    set_random_seed, ABLATION_STUDY_RESULTS
)
from utils import (
    evaluate_model, compute_mrap, compute_pruning_statistics,
    save_results, get_cifar100_dataloaders
)
from upscale_aware.trainer import UPSCALEAwareTrainer


def run_ablation_experiment(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    ablation_config: Dict[str, Any],
    pruning_ratio: float = 0.5
) -> Dict[str, float]:
    """Run ablation experiment with specific configuration.

    Args:
        model: Neural network model
        train_loader: Training dataloader
        test_loader: Test dataloader
        ablation_config: Ablation configuration
        pruning_ratio: Pruning ratio

    Returns:
        Dictionary with evaluation metrics
    """
    # Create trainer config with ablation settings
    trainer_config = {
        **TRAINING_CONFIG,
        'pruning_ratio': pruning_ratio,
        'lambda_proxy': ablation_config.get('lambda_proxy', 0.5),
        'lambda_saliency': ablation_config.get('lambda_saliency', 0.2),
        'temperature_annealing': ablation_config.get('temperature_annealing', True),
        'num_epochs': 5,  # Reduced for ablation
        'fine_tune_epochs': 3,
    }

    # Create trainer
    trainer = UPSCALEAwareTrainer(
        model=copy.deepcopy(model),
        train_loader=train_loader,
        config=trainer_config
    )

    # Train
    print(f"Training with config: {ablation_config['name']}")
    metrics_history = trainer.train(epochs=trainer_config['num_epochs'], return_metrics=True)

    # Apply pruning
    masks = trainer.apply_pruning()

    # Fine-tune (MANDATORY)
    trainer.fine_tune(masks, epochs=trainer_config['fine_tune_epochs'])

    # Evaluate
    pruned_model = trainer.model
    metrics = evaluate_model(pruned_model, test_loader, device=trainer_config['device'])

    # Add MRAP
    sample_input = next(iter(test_loader))[0][:1]
    metrics['mrap'] = compute_mrap(pruned_model, sample_input)

    # Add training metrics
    if metrics_history:
        metrics['final_proxy_loss'] = metrics_history.get('proxy_loss', [0])[-1] if 'proxy_loss' in metrics_history else 0
        metrics['final_saliency_loss'] = metrics_history.get('saliency_loss', [0])[-1] if 'saliency_loss' in metrics_history else 0
        metrics['final_task_loss'] = metrics_history.get('task_loss', [0])[-1] if 'task_loss' in metrics_history else 0

    # Add efficiency metrics
    pruning_stats = compute_pruning_statistics(model, pruned_model)
    metrics.update(pruning_stats)

    return metrics


def run_ablation_study():
    """Run ablation study experiments."""
    print("=" * 60)
    print("ABLATION STUDY EXPERIMENTS")
    print("=" * 60)

    # Get dataloaders
    train_loader, test_loader = get_cifar100_dataloaders(
        batch_size=TRAINING_CONFIG['batch_size'],
        num_workers=TRAINING_CONFIG['num_workers']
    )

    # Load model
    print("Loading ResNet18...")
    model = torchvision.models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 100)  # CIFAR-100

    # Results storage
    all_results = {
        'config': {
            'ablation_configs': ABLATION_CONFIGS,
            'pruning_ratio': 0.5,  # Fixed for ablation
            'num_runs': NUM_RUNS,
        },
        'results': {}
    }

    # Test each ablation configuration
    for config_key, config in ABLATION_CONFIGS.items():
        print(f"\n{'='*40}")
        print(f"Ablation Config: {config['name']}")
        print(f"  Lambda Proxy: {config['lambda_proxy']}")
        print(f"  Lambda Saliency: {config['lambda_saliency']}")
        print(f"  Temperature Annealing: {config['temperature_annealing']}")
        print(f"{'='*40}")

        # Multiple runs
        run_results = []

        for run in range(min(NUM_RUNS, 3)):  # Reduced for speed
            print(f"\nRun {run + 1}/{min(NUM_RUNS, 3)}")
            set_random_seed(42 + run)

            metrics = run_ablation_experiment(
                model, train_loader, test_loader, config
            )

            run_results.append(metrics)

            # Print run results
            print(f"  Accuracy: {metrics['accuracy_top1']:.2f}%")
            print(f"  MRAP: {metrics['mrap']:.2f}")
            print(f"  Speedup: {metrics.get('speedup', 0):.2f}x")

        # Store results
        all_results['results'][config_key] = {
            'config': config,
            'runs': run_results,
            'summary': {
                metric: {
                    'mean': np.mean([r.get(metric, 0) for r in run_results]),
                    'std': np.std([r.get(metric, 0) for r in run_results])
                }
                for metric in run_results[0].keys()
            }
        }

    # Analyze component contributions
    print("\n" + "=" * 60)
    print("COMPONENT CONTRIBUTION ANALYSIS")
    print("=" * 60)

    # Calculate improvements
    baseline_acc = all_results['results']['task_only']['summary']['accuracy_top1']['mean']
    baseline_mrap = all_results['results']['task_only']['summary']['mrap']['mean']

    print(f"\nBaseline (Task Loss Only):")
    print(f"  Accuracy: {baseline_acc:.2f}%")
    print(f"  MRAP: {baseline_mrap:.2f}")

    for config_key in ['no_proxy', 'no_saliency', 'full']:
        if config_key in all_results['results']:
            summary = all_results['results'][config_key]['summary']
            acc = summary['accuracy_top1']['mean']
            mrap = summary['mrap']['mean']

            acc_diff = acc - baseline_acc
            mrap_diff = ((mrap - baseline_mrap) / baseline_mrap) * 100 if baseline_mrap > 0 else 0

            print(f"\n{ABLATION_CONFIGS[config_key]['name']}:")
            print(f"  Accuracy: {acc:.2f}% ({acc_diff:+.2f}%)")
            print(f"  MRAP: {mrap:.2f} ({mrap_diff:+.1f}%)")

            # Component contribution
            if config_key == 'no_proxy':
                proxy_contribution = all_results['results']['full']['summary']['mrap']['mean'] - mrap
                print(f"  → Proxy Loss Contribution to MRAP: {proxy_contribution:.2f}")
            elif config_key == 'no_saliency':
                saliency_contribution = all_results['results']['full']['summary']['mrap']['mean'] - mrap
                print(f"  → Saliency Contribution to MRAP: {saliency_contribution:.2f}")

    # Save results
    save_results(all_results, ABLATION_STUDY_RESULTS)
    print(f"\n✅ Ablation study complete!")
    print(f"Results saved to: {ABLATION_STUDY_RESULTS}")

    return all_results


if __name__ == "__main__":
    # Run ablation study
    results = run_ablation_study()

    # Print key findings
    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)

    full_mrap = results['results']['full']['summary']['mrap']['mean']
    no_proxy_mrap = results['results']['no_proxy']['summary']['mrap']['mean']
    no_saliency_mrap = results['results']['no_saliency']['summary']['mrap']['mean']
    task_only_mrap = results['results']['task_only']['summary']['mrap']['mean']

    proxy_importance = ((full_mrap - no_proxy_mrap) / full_mrap) * 100
    saliency_importance = ((full_mrap - no_saliency_mrap) / full_mrap) * 100

    print(f"\n1. Proxy Loss Importance: {proxy_importance:.1f}% of MRAP improvement")
    print(f"2. Saliency Importance: {saliency_importance:.1f}% of MRAP improvement")
    print(f"3. Full Method MRAP Gain: {((full_mrap - task_only_mrap) / task_only_mrap * 100):.1f}%")

    if proxy_importance > 50:
        print("\n✅ Proxy loss is the PRIMARY contributor (>50%) - validates our core contribution!")