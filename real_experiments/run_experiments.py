#!/usr/bin/env python3
"""
Master Experiment Orchestrator for UPSCALE-Aware Pruning

Coordinates all experiments with proper validation, logging, and error handling.

Author: UPSCALE-Aware Pruning Research Team
Date: 2025-10-29
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime
import json

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    validate_configuration,
    print_configuration_summary,
    Paths, ExperimentConfig
)


def setup_logging():
    """Setup logging to file and console."""
    import logging

    log_file = Paths.LOGS_DIR / f"experiment_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"

    logging.basicConfig(
        level=getattr(logging, ExperimentConfig.LOG_LEVEL),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

    return logging.getLogger(__name__)


def run_experiment(experiment_name, logger):
    """Run a single experiment.

    Args:
        experiment_name: Name of experiment to run
        logger: Logger instance

    Returns:
        success: True if experiment completed successfully
    """
    logger.info(f"Starting experiment: {experiment_name}")

    try:
        if experiment_name == 'baseline_comparison':
            from experiments.baseline_comparison import run_baseline_comparison
            results = run_baseline_comparison()

        elif experiment_name == 'ablation_study':
            from experiments.ablation_study import run_ablation_study
            results = run_ablation_study()

        elif experiment_name == 'scaling_analysis':
            from experiments.scaling_analysis import run_scaling_analysis
            results = run_scaling_analysis()

        elif experiment_name == 'mrap_verification':
            from experiments.mrap_verification import run_mrap_verification
            results = run_mrap_verification()

        else:
            logger.error(f"Unknown experiment: {experiment_name}")
            return False

        logger.info(f"✅ Experiment {experiment_name} completed successfully")
        return True

    except Exception as e:
        logger.error(f"❌ Experiment {experiment_name} failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main orchestrator function."""
    parser = argparse.ArgumentParser(
        description='Run UPSCALE-Aware Pruning Experiments',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all experiments
  python run_experiments.py --all

  # Run specific experiment
  python run_experiments.py --experiment baseline_comparison

  # Run multiple experiments
  python run_experiments.py --experiment baseline_comparison ablation_study

  # Validate configuration only
  python run_experiments.py --validate-only
        """
    )

    parser.add_argument(
        '--experiment', '-e',
        nargs='+',
        choices=['baseline_comparison', 'ablation_study', 'scaling_analysis', 'mrap_verification'],
        help='Specific experiments to run'
    )

    parser.add_argument(
        '--all', '-a',
        action='store_true',
        help='Run all experiments'
    )

    parser.add_argument(
        '--validate-only', '-v',
        action='store_true',
        help='Only validate configuration, do not run experiments'
    )

    parser.add_argument(
        '--skip-validation',
        action='store_true',
        help='Skip configuration validation (not recommended)'
    )

    args = parser.parse_args()

    # Setup logging
    logger = setup_logging()

    print("\n" + "="*60)
    print("UPSCALE-AWARE PRUNING EXPERIMENT SUITE")
    print("="*60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    # Validate configuration
    if not args.skip_validation:
        logger.info("Validating configuration...")
        if not validate_configuration():
            logger.error("❌ Configuration validation failed!")
            sys.exit(1)
        print_configuration_summary()
    else:
        logger.warning("⚠️  Skipping configuration validation")

    if args.validate_only:
        logger.info("✅ Validation complete. Exiting (--validate-only)")
        sys.exit(0)

    # Determine which experiments to run
    if args.all:
        experiments = ['baseline_comparison', 'ablation_study', 'scaling_analysis', 'mrap_verification']
    elif args.experiment:
        experiments = args.experiment
    else:
        logger.error("❌ No experiments specified. Use --all or --experiment")
        parser.print_help()
        sys.exit(1)

    logger.info(f"Experiments to run: {experiments}")

    # Run experiments
    results_summary = {}
    for experiment_name in experiments:
        success = run_experiment(experiment_name, logger)
        results_summary[experiment_name] = 'SUCCESS' if success else 'FAILED'

    # Print summary
    print("\n" + "="*60)
    print("EXPERIMENT SUITE SUMMARY")
    print("="*60)
    for experiment, status in results_summary.items():
        status_symbol = "✅" if status == 'SUCCESS' else "❌"
        print(f"{status_symbol} {experiment}: {status}")
    print("="*60)
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

    # Exit with appropriate code
    if all(status == 'SUCCESS' for status in results_summary.values()):
        logger.info("✅ All experiments completed successfully")
        sys.exit(0)
    else:
        logger.error("❌ Some experiments failed")
        sys.exit(1)


if __name__ == '__main__':
    main()
