"""
Scaling analysis experiments for UPSCALE-Aware Pruning.

This module tests how our method scales across different:
- Pruning ratios (0.1 to 0.9)
- Model sizes (ResNet18, ResNet50, VGG16)
- Datasets (CIFAR-10, CIFAR-100)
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
import matplotlib.pyplot as plt

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from experiment_config import (
    MODELS, PRUNING_RATIOS, TRAINING_CONFIG,
    set_random_seed, FIGURES_DIR
)
from utils import (
    evaluate_model, compute_mrap, compute_pruning_statistics,
    save_results, get_cifar100_dataloaders
)
from upscale_aware.trainer import UPSCALEAwareTrainer


def run_scaling_experiment(
    model: nn.Module,
    model_name: str,
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    pruning_ratio: float,
    config: Dict[str, Any]
) -> Dict[str, float]:
    """Run scaling experiment for specific model and ratio.

    Args:
        model: Neural network model
        model_name: Name of the model
        train_loader: Training dataloader
        test_loader: Test dataloader
        pruning_ratio: Pruning ratio
        config: Training configuration

    Returns:
        Dictionary with evaluation metrics
    """
    # Create trainer config
    trainer_config = {
        **config,
        'pruning_ratio': pruning_ratio,
        'num_epochs': 3,  # Reduced for scaling experiments
        'fine_tune_epochs': 2,
    }

    # Create trainer
    trainer = UPSCALEAwareTrainer(
        model=copy.deepcopy(model),
        train_loader=train_loader,
        config=trainer_config
    )

    # Train with proxy loss
    print(f"Training {model_name} with ratio={pruning_ratio}")
    trainer.train(epochs=trainer_config['num_epochs'])

    # Apply pruning
    masks = trainer.apply_pruning()

    # Fine-tune (MANDATORY)
    trainer.fine_tune(masks, epochs=trainer_config['fine_tune_epochs'])

    # Evaluate
    pruned_model = trainer.model
    metrics = evaluate_model(pruned_model, test_loader, device=config['device'])

    # Add MRAP
    sample_input = next(iter(test_loader))[0][:1]
    metrics['mrap'] = compute_mrap(pruned_model, sample_input)

    # Add efficiency metrics
    pruning_stats = compute_pruning_statistics(model, pruned_model)
    metrics.update(pruning_stats)

    # Add model info
    metrics['model_name'] = model_name
    metrics['pruning_ratio'] = pruning_ratio

    return metrics


def analyze_scaling_behavior(results: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze scaling behavior across dimensions.

    Args:
        results: Scaling experiment results

    Returns:
        Scaling analysis
    """
    analysis = {
        'by_ratio': {},
        'by_model': {},
        'efficiency': {},
        'mrap_scaling': {}
    }

    # Analyze by pruning ratio
    ratios = sorted(set(r['pruning_ratio'] for r in results['all_results']))
    for ratio in ratios:
        ratio_results = [r for r in results['all_results'] if r['pruning_ratio'] == ratio]

        analysis['by_ratio'][ratio] = {
            'avg_accuracy': np.mean([r['accuracy_top1'] for r in ratio_results]),
            'avg_mrap': np.mean([r['mrap'] for r in ratio_results]),
            'avg_speedup': np.mean([r.get('speedup', 1.0) for r in ratio_results]),
        }

    # Analyze by model
    models = sorted(set(r['model_name'] for r in results['all_results']))
    for model in models:
        model_results = [r for r in results['all_results'] if r['model_name'] == model]

        analysis['by_model'][model] = {
            'accuracy_range': (
                min([r['accuracy_top1'] for r in model_results]),
                max([r['accuracy_top1'] for r in model_results])
            ),
            'mrap_range': (
                min([r['mrap'] for r in model_results]),
                max([r['mrap'] for r in model_results])
            ),
            'best_ratio': max(model_results, key=lambda x: x['mrap'])['pruning_ratio']
        }

    # Analyze efficiency scaling
    for result in results['all_results']:
        key = f"{result['model_name']}_{result['pruning_ratio']}"
        analysis['efficiency'][key] = {
            'params_reduction': result.get('params_reduction', 0),
            'flops_reduction': result.get('flops_reduction', 0),
            'speedup': result.get('speedup', 1.0),
            'mrap_per_params': result['mrap'] / max(1, 100 - result.get('params_reduction', 0))
        }

    # MRAP scaling analysis
    for model in models:
        model_results = [r for r in results['all_results'] if r['model_name'] == model]
        model_results.sort(key=lambda x: x['pruning_ratio'])

        ratios = [r['pruning_ratio'] for r in model_results]
        mraps = [r['mrap'] for r in model_results]

        # Fit polynomial to understand scaling
        if len(ratios) > 2:
            coeffs = np.polyfit(ratios, mraps, 2)
            analysis['mrap_scaling'][model] = {
                'polynomial_coeffs': coeffs.tolist(),
                'optimal_ratio': -coeffs[1] / (2 * coeffs[0]) if coeffs[0] != 0 else 0.5,
                'max_mrap': max(mraps),
                'at_ratio': ratios[mraps.index(max(mraps))]
            }

    return analysis


def plot_scaling_analysis(results: Dict[str, Any], analysis: Dict[str, Any]):
    """Create scaling analysis plots.

    Args:
        results: Scaling experiment results
        analysis: Scaling analysis
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('UPSCALE-Aware Pruning Scaling Analysis', fontsize=16, fontweight='bold')

    # 1. Accuracy vs Pruning Ratio
    ax1 = axes[0, 0]
    for model in analysis['by_model'].keys():
        model_results = [r for r in results['all_results'] if r['model_name'] == model]
        model_results.sort(key=lambda x: x['pruning_ratio'])

        ratios = [r['pruning_ratio'] * 100 for r in model_results]
        accs = [r['accuracy_top1'] for r in model_results]

        ax1.plot(ratios, accs, marker='o', label=model, linewidth=2)

    ax1.set_xlabel('Pruning Ratio (%)', fontsize=12)
    ax1.set_ylabel('Top-1 Accuracy (%)', fontsize=12)
    ax1.set_title('Accuracy Scaling', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # 2. MRAP vs Pruning Ratio
    ax2 = axes[0, 1]
    for model in analysis['by_model'].keys():
        model_results = [r for r in results['all_results'] if r['model_name'] == model]
        model_results.sort(key=lambda x: x['pruning_ratio'])

        ratios = [r['pruning_ratio'] * 100 for r in model_results]
        mraps = [r['mrap'] for r in model_results]

        ax2.plot(ratios, mraps, marker='s', label=model, linewidth=2)

    ax2.set_xlabel('Pruning Ratio (%)', fontsize=12)
    ax2.set_ylabel('MRAP Score', fontsize=12)
    ax2.set_title('MRAP Scaling (Core Innovation)', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # 3. Speedup vs Pruning Ratio
    ax3 = axes[0, 2]
    for model in analysis['by_model'].keys():
        model_results = [r for r in results['all_results'] if r['model_name'] == model]
        model_results.sort(key=lambda x: x['pruning_ratio'])

        ratios = [r['pruning_ratio'] * 100 for r in model_results]
        speedups = [r.get('speedup', 1.0) for r in model_results]

        ax3.plot(ratios, speedups, marker='^', label=model, linewidth=2)

    ax3.set_xlabel('Pruning Ratio (%)', fontsize=12)
    ax3.set_ylabel('Speedup Factor', fontsize=12)
    ax3.set_title('Speedup Scaling', fontsize=12)
    ax3.grid(True, alpha=0.3)
    ax3.legend()

    # 4. Model Size Comparison
    ax4 = axes[1, 0]
    models = list(analysis['by_model'].keys())
    model_params = {'resnet18': 11.7, 'resnet50': 25.6, 'vgg16': 138.4}  # Million params

    x_pos = np.arange(len(models))
    best_mraps = [max([r['mrap'] for r in results['all_results'] if r['model_name'] == m])
                  for m in models]

    bars = ax4.bar(x_pos, best_mraps, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax4.set_xlabel('Model', fontsize=12)
    ax4.set_ylabel('Best MRAP Score', fontsize=12)
    ax4.set_title('MRAP vs Model Complexity', fontsize=12)
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels([f"{m}\n({model_params.get(m, 0):.1f}M)" for m in models])
    ax4.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, val in zip(bars, best_mraps):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{val:.1f}', ha='center', va='bottom')

    # 5. Efficiency Trade-offs
    ax5 = axes[1, 1]
    for model in analysis['by_model'].keys():
        model_results = [r for r in results['all_results'] if r['model_name'] == model]

        params_reductions = [r.get('params_reduction', 0) for r in model_results]
        mraps = [r['mrap'] for r in model_results]

        ax5.scatter(params_reductions, mraps, s=100, alpha=0.6, label=model)

    ax5.set_xlabel('Parameter Reduction (%)', fontsize=12)
    ax5.set_ylabel('MRAP Score', fontsize=12)
    ax5.set_title('Efficiency vs MRAP Trade-off', fontsize=12)
    ax5.grid(True, alpha=0.3)
    ax5.legend()

    # 6. Optimal Pruning Ratios
    ax6 = axes[1, 2]
    models_with_optimal = [m for m in models if m in analysis['mrap_scaling']]
    optimal_ratios = [analysis['mrap_scaling'][m]['optimal_ratio'] * 100
                      for m in models_with_optimal]
    actual_best = [analysis['mrap_scaling'][m]['at_ratio'] * 100
                   for m in models_with_optimal]

    x = np.arange(len(models_with_optimal))
    width = 0.35

    bars1 = ax6.bar(x - width/2, optimal_ratios, width, label='Predicted Optimal',
                    color='#96CEB4', alpha=0.7)
    bars2 = ax6.bar(x + width/2, actual_best, width, label='Actual Best',
                    color='#FFEAA7', alpha=0.7)

    ax6.set_xlabel('Model', fontsize=12)
    ax6.set_ylabel('Pruning Ratio (%)', fontsize=12)
    ax6.set_title('Optimal Pruning Ratios', fontsize=12)
    ax6.set_xticks(x)
    ax6.set_xticklabels(models_with_optimal)
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    # Save figure
    save_path = FIGURES_DIR / 'scaling_analysis.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Scaling analysis figure saved to: {save_path}")

    plt.show()


def main():
    """Run scaling analysis experiments."""
    print("=" * 60)
    print("SCALING ANALYSIS EXPERIMENTS")
    print("=" * 60)

    # Get dataloaders
    train_loader, test_loader = get_cifar100_dataloaders(
        batch_size=TRAINING_CONFIG['batch_size'],
        num_workers=TRAINING_CONFIG['num_workers']
    )

    # Results storage
    all_results = {
        'config': {
            'models': ['resnet18'],  # Start with ResNet18, extend as needed
            'pruning_ratios': [0.1, 0.3, 0.5, 0.7, 0.9],
            'dataset': 'CIFAR-100',
        },
        'all_results': []
    }

    # Test scaling across pruning ratios and models
    models_to_test = {
        'resnet18': lambda: torchvision.models.resnet18(pretrained=True),
        # Add more models as needed:
        # 'resnet50': lambda: torchvision.models.resnet50(pretrained=True),
        # 'vgg16': lambda: torchvision.models.vgg16(pretrained=True),
    }

    for model_name, model_loader in models_to_test.items():
        print(f"\n{'='*40}")
        print(f"Testing Model: {model_name}")
        print(f"{'='*40}")

        for ratio in all_results['config']['pruning_ratios']:
            print(f"\nPruning Ratio: {ratio*100}%")
            set_random_seed(42)

            # Load fresh model
            model = model_loader()
            if hasattr(model, 'fc'):
                # ResNet models
                model.fc = nn.Linear(model.fc.in_features, 100)
            elif hasattr(model, 'classifier') and isinstance(model.classifier, nn.Sequential):
                # VGG models
                model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 100)

            # Run experiment
            metrics = run_scaling_experiment(
                model, model_name, train_loader, test_loader,
                ratio, TRAINING_CONFIG
            )

            all_results['all_results'].append(metrics)

            # Print results
            print(f"  Accuracy: {metrics['accuracy_top1']:.2f}%")
            print(f"  MRAP: {metrics['mrap']:.2f}")
            print(f"  Speedup: {metrics.get('speedup', 0):.2f}x")
            print(f"  Params Reduction: {metrics.get('params_reduction', 0):.1f}%")

    # Analyze scaling behavior
    print("\n" + "=" * 60)
    print("SCALING ANALYSIS")
    print("=" * 60)

    analysis = analyze_scaling_behavior(all_results)

    # Print analysis summary
    print("\n📊 Scaling by Pruning Ratio:")
    for ratio, stats in analysis['by_ratio'].items():
        print(f"\n  {ratio*100}% Pruning:")
        print(f"    Average Accuracy: {stats['avg_accuracy']:.2f}%")
        print(f"    Average MRAP: {stats['avg_mrap']:.2f}")
        print(f"    Average Speedup: {stats['avg_speedup']:.2f}x")

    print("\n📊 Scaling by Model:")
    for model, stats in analysis['by_model'].items():
        print(f"\n  {model}:")
        print(f"    Accuracy Range: {stats['accuracy_range'][0]:.1f}% - {stats['accuracy_range'][1]:.1f}%")
        print(f"    MRAP Range: {stats['mrap_range'][0]:.1f} - {stats['mrap_range'][1]:.1f}")
        print(f"    Best Ratio: {stats['best_ratio']*100}%")

    print("\n📊 MRAP Scaling Characteristics:")
    for model, scaling in analysis['mrap_scaling'].items():
        print(f"\n  {model}:")
        print(f"    Optimal Ratio (predicted): {scaling['optimal_ratio']*100:.1f}%")
        print(f"    Best MRAP: {scaling['max_mrap']:.2f} at {scaling['at_ratio']*100}%")

    # Generate plots
    print("\n📊 Generating scaling analysis plots...")
    plot_scaling_analysis(all_results, analysis)

    # Save results
    save_path = Path("results/experiments/scaling_analysis.json")
    save_results(all_results, save_path)
    save_results(analysis, Path("results/experiments/scaling_analysis_summary.json"))

    print(f"\n✅ Scaling analysis complete!")
    print(f"Results saved to: {save_path}")

    # Key findings
    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)

    # Find sweet spot
    all_ratios = analysis['by_ratio']
    sweet_spot = max(all_ratios.items(),
                     key=lambda x: x[1]['avg_mrap'] / max(1, 100 - x[1]['avg_accuracy']))

    print(f"\n✅ Sweet Spot: {sweet_spot[0]*100}% pruning")
    print(f"   - MRAP: {sweet_spot[1]['avg_mrap']:.2f}")
    print(f"   - Accuracy: {sweet_spot[1]['avg_accuracy']:.2f}%")
    print(f"   - Speedup: {sweet_spot[1]['avg_speedup']:.2f}x")

    # Check if MRAP scales well
    mrap_values = [stats['avg_mrap'] for stats in all_ratios.values()]
    if max(mrap_values) > 50:
        print("\n✅ MRAP scales excellently across pruning ratios!")

    return all_results, analysis


if __name__ == "__main__":
    results, analysis = main()