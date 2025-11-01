#!/usr/bin/env python3
"""
Master Execution Script for REAL Experiments
============================================
This script orchestrates the execution of all experiments with proper monitoring,
validation, and evidence collection.

IMPORTANT: This will run for 7-10 DAYS on GPU!
"""

import sys
import os
import time
import torch
import logging
import subprocess
import multiprocessing as mp
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import json
import argparse

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "experiments"))

# Import monitoring and validation
from experiments.monitoring.experiment_monitor import ExperimentMonitor
from experiments.validation.evidence_validator import EvidenceValidator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('master_execution.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ExperimentOrchestrator:
    """Orchestrates execution of all experiments."""

    def __init__(self, gpu_id: int = 0, dry_run: bool = False):
        """Initialize orchestrator.

        Args:
            gpu_id: GPU device ID to use
            dry_run: If True, only show what would be executed
        """
        self.gpu_id = gpu_id
        self.dry_run = dry_run
        self.start_time = datetime.now()

        # Set environment variables
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

        # Experiment configurations
        self.experiments = {
            'baseline_comparison': {
                'script': 'experiments/baseline_comparison_fixed.py',
                'expected_hours': 168,  # 7 days
                'priority': 1,
                'description': 'Compare UPSCALE-Aware vs LAMP, FPGM, HRank baselines'
            },
            'ablation_study': {
                'script': 'experiments/ablation_study_fixed.py',
                'expected_hours': 72,  # 3 days
                'priority': 2,
                'description': 'Component contribution analysis (proxy loss, saliency, annealing)'
            },
            'scaling_analysis': {
                'script': 'experiments/scaling_analysis.py',
                'expected_hours': 48,  # 2 days
                'priority': 3,
                'description': 'Model size and dataset scaling experiments'
            },
            'statistical_tests': {
                'script': 'experiments/statistical_tests_fixed.py',
                'expected_hours': 0.5,  # 30 minutes
                'priority': 4,
                'description': 'Statistical significance testing (requires completed experiments)'
            },
            'generate_visualizations': {
                'script': 'experiments/visualize_results.py',
                'expected_hours': 0.5,  # 30 minutes
                'priority': 5,
                'description': 'Generate paper-ready figures and tables'
            }
        }

        # Execution status
        self.status = {exp: 'pending' for exp in self.experiments}
        self.monitors = {}
        self.processes = {}

        logger.info(f"Orchestrator initialized on GPU {gpu_id}")
        logger.info(f"Dry run mode: {dry_run}")

    def check_prerequisites(self) -> bool:
        """Check all prerequisites before starting experiments."""
        logger.info("\nCHECKING PREREQUISITES")
        logger.info("="*60)

        checks_passed = True

        # 1. Check GPU availability
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(self.gpu_id)
            gpu_memory = torch.cuda.get_device_properties(self.gpu_id).total_memory / (1024**3)
            logger.info(f"✅ GPU Available: {gpu_name} ({gpu_memory:.1f} GB)")

            if gpu_memory < 8:
                logger.warning(f"⚠️ GPU memory is low: {gpu_memory:.1f} GB (recommended: ≥8 GB)")
        else:
            logger.error("❌ NO GPU AVAILABLE!")
            checks_passed = False

        # 2. Check Python version
        python_version = sys.version_info
        if python_version.major == 3 and python_version.minor >= 8:
            logger.info(f"✅ Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
        else:
            logger.error(f"❌ Python version too old: {python_version}")
            checks_passed = False

        # 3. Check required packages
        required_packages = ['torch', 'torchvision', 'numpy', 'scipy', 'matplotlib', 'tqdm']
        for package in required_packages:
            try:
                __import__(package)
                logger.info(f"✅ Package available: {package}")
            except ImportError:
                logger.error(f"❌ Missing package: {package}")
                checks_passed = False

        # 4. Check disk space
        disk_usage = os.statvfs('.')
        free_gb = (disk_usage.f_bavail * disk_usage.f_frsize) / (1024**3)
        if free_gb > 50:
            logger.info(f"✅ Disk space: {free_gb:.1f} GB free")
        else:
            logger.warning(f"⚠️ Low disk space: {free_gb:.1f} GB (recommended: >50 GB)")

        # 5. Check for existing results (warn about overwrite)
        results_dir = Path("results/experiments")
        if results_dir.exists() and list(results_dir.glob("*.json")):
            logger.warning("⚠️ Existing results found - they will be overwritten!")
            logger.warning("   Back up important results before continuing")

        # 6. Create required directories
        required_dirs = [
            "checkpoints",
            "results/experiments",
            "evidence",
            "logs",
            "figures"
        ]
        for dir_path in required_dirs:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
            logger.info(f"✅ Directory ready: {dir_path}")

        return checks_passed

    def estimate_total_time(self) -> timedelta:
        """Estimate total execution time."""
        total_hours = sum(exp['expected_hours'] for exp in self.experiments.values())
        return timedelta(hours=total_hours)

    def run_experiment(self, exp_name: str) -> bool:
        """Run a single experiment with monitoring.

        Args:
            exp_name: Name of experiment to run

        Returns:
            True if successful, False otherwise
        """
        exp_config = self.experiments[exp_name]
        logger.info(f"\n{'='*60}")
        logger.info(f"STARTING: {exp_name}")
        logger.info(f"Description: {exp_config['description']}")
        logger.info(f"Expected duration: {exp_config['expected_hours']} hours")
        logger.info(f"{'='*60}")

        if self.dry_run:
            logger.info("DRY RUN - Would execute: python " + exp_config['script'])
            time.sleep(2)  # Simulate some processing
            self.status[exp_name] = 'completed (dry run)'
            return True

        try:
            # Start monitoring
            monitor = ExperimentMonitor(exp_name, exp_config['expected_hours'])
            monitor.start_monitoring()
            self.monitors[exp_name] = monitor

            # Start experiment process
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = str(self.gpu_id)

            process = subprocess.Popen(
                ['python', exp_config['script']],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True
            )
            self.processes[exp_name] = process
            self.status[exp_name] = 'running'

            logger.info(f"Process started with PID: {process.pid}")

            # Monitor process execution
            start_time = time.time()
            check_interval = 60  # Check every minute

            while process.poll() is None:
                # Check process status
                elapsed = time.time() - start_time
                elapsed_hours = elapsed / 3600

                # Get monitor status
                monitor_status = monitor.get_status()

                # Log progress
                if int(elapsed) % 300 == 0:  # Every 5 minutes
                    logger.info(f"  Progress: {monitor_status['progress_percent']:.1f}% "
                              f"({elapsed_hours:.1f}/{exp_config['expected_hours']} hours)")
                    logger.info(f"  Checkpoints: {monitor_status['checkpoints']}, "
                              f"GPU: {monitor_status['last_gpu_util']:.1f}%")

                # Check for timeout
                if elapsed_hours > exp_config['expected_hours'] * 1.5:
                    logger.warning(f"Experiment exceeding expected time (150% of estimate)")

                time.sleep(check_interval)

            # Process completed
            return_code = process.returncode
            stdout, stderr = process.communicate()

            # Stop monitoring
            monitor.stop_monitoring()

            if return_code == 0:
                logger.info(f"✅ {exp_name} COMPLETED SUCCESSFULLY")
                self.status[exp_name] = 'completed'

                # Validate evidence
                validator = EvidenceValidator()
                validation_results = validator.validate_experiment(exp_name)
                verdict = validation_results['verdict']

                if verdict == 'FULLY_VALIDATED':
                    logger.info(f"✅ Evidence FULLY VALIDATED for {exp_name}")
                elif verdict == 'PARTIALLY_VALIDATED':
                    logger.warning(f"⚠️ Evidence PARTIALLY VALIDATED for {exp_name}")
                else:
                    logger.error(f"❌ Evidence NOT VALIDATED for {exp_name}")

                return True
            else:
                logger.error(f"❌ {exp_name} FAILED with return code {return_code}")
                logger.error(f"Error output: {stderr[-1000:]}")  # Last 1000 chars
                self.status[exp_name] = 'failed'
                return False

        except Exception as e:
            logger.error(f"❌ Exception running {exp_name}: {e}")
            self.status[exp_name] = 'error'
            return False

    def run_all_experiments(self):
        """Run all experiments in priority order."""
        logger.info("\n" + "="*60)
        logger.info("STARTING FULL EXPERIMENT SUITE")
        logger.info("="*60)

        # Sort by priority
        sorted_experiments = sorted(
            self.experiments.items(),
            key=lambda x: x[1]['priority']
        )

        total_expected = self.estimate_total_time()
        logger.info(f"Total expected time: {total_expected.days} days, {total_expected.seconds//3600} hours")
        logger.info(f"Estimated completion: {self.start_time + total_expected}")

        if not self.dry_run:
            response = input("\n⚠️ This will run for 7-10 DAYS. Continue? (yes/no): ")
            if response.lower() != 'yes':
                logger.info("Execution cancelled by user")
                return

        # Run experiments
        for exp_name, _ in sorted_experiments:
            success = self.run_experiment(exp_name)

            if not success and exp_name in ['baseline_comparison', 'ablation_study']:
                logger.error(f"Critical experiment {exp_name} failed. Stopping execution.")
                break

            # Save status after each experiment
            self.save_status()

    def save_status(self):
        """Save execution status to file."""
        status_file = Path("execution_status.json")
        status_data = {
            'start_time': self.start_time.isoformat(),
            'gpu_id': self.gpu_id,
            'experiments': self.status,
            'last_updated': datetime.now().isoformat()
        }

        with open(status_file, 'w') as f:
            json.dump(status_data, f, indent=2)

        logger.info(f"Status saved to {status_file}")

    def generate_final_report(self):
        """Generate final execution report."""
        logger.info("\n" + "="*60)
        logger.info("FINAL EXECUTION REPORT")
        logger.info("="*60)

        total_time = datetime.now() - self.start_time
        logger.info(f"Total execution time: {total_time}")

        # Status summary
        completed = sum(1 for s in self.status.values() if 'completed' in s)
        failed = sum(1 for s in self.status.values() if 'failed' in s or 'error' in s)
        pending = sum(1 for s in self.status.values() if s == 'pending')

        logger.info(f"\nExperiment Status:")
        logger.info(f"  Completed: {completed}/{len(self.experiments)}")
        logger.info(f"  Failed: {failed}/{len(self.experiments)}")
        logger.info(f"  Pending: {pending}/{len(self.experiments)}")

        # Individual status
        logger.info(f"\nDetailed Status:")
        for exp_name, status in self.status.items():
            symbol = "✅" if "completed" in status else "❌" if "failed" in status else "⏳"
            logger.info(f"  {symbol} {exp_name}: {status}")

        # Evidence summary
        evidence_dir = Path("evidence")
        if evidence_dir.exists():
            evidence_files = list(evidence_dir.rglob("*.json"))
            logger.info(f"\nEvidence collected: {len(evidence_files)} files")

        # Checkpoints summary
        checkpoint_dir = Path("checkpoints")
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob("*.pt"))
            total_size = sum(c.stat().st_size for c in checkpoints) / (1024**3)
            logger.info(f"Checkpoints saved: {len(checkpoints)} files ({total_size:.1f} GB)")

        # Results summary
        results_dir = Path("results/experiments")
        if results_dir.exists():
            results_files = list(results_dir.glob("*.json"))
            logger.info(f"Results generated: {len(results_files)} files")

        # Save report
        report_file = Path("final_execution_report.txt")
        with open(report_file, 'w') as f:
            f.write(f"FINAL EXECUTION REPORT\n")
            f.write(f"{'='*60}\n")
            f.write(f"Start: {self.start_time}\n")
            f.write(f"End: {datetime.now()}\n")
            f.write(f"Duration: {total_time}\n")
            f.write(f"GPU: {self.gpu_id}\n")
            f.write(f"\nStatus:\n")
            for exp_name, status in self.status.items():
                f.write(f"  {exp_name}: {status}\n")

        logger.info(f"\nReport saved to {report_file}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description='Run REAL experiments for UPSCALE-Aware Pruning')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID (default: 0)')
    parser.add_argument('--dry-run', action='store_true', help='Show what would be executed without running')
    parser.add_argument('--experiment', type=str, help='Run specific experiment only')
    parser.add_argument('--validate-only', type=str, help='Only validate existing experiment results')
    args = parser.parse_args()

    # Validate only mode
    if args.validate_only:
        logger.info(f"Validating experiment: {args.validate_only}")
        validator = EvidenceValidator()
        results = validator.validate_experiment(args.validate_only)
        validator.save_validation_report()
        verdict = results['verdict']
        logger.info(f"Validation verdict: {verdict}")
        sys.exit(0 if verdict in ['FULLY_VALIDATED', 'PARTIALLY_VALIDATED'] else 1)

    # Create orchestrator
    orchestrator = ExperimentOrchestrator(gpu_id=args.gpu, dry_run=args.dry_run)

    # Check prerequisites
    if not orchestrator.check_prerequisites():
        logger.error("Prerequisites not met. Please fix issues before continuing.")
        sys.exit(1)

    # Run experiments
    try:
        if args.experiment:
            # Run single experiment
            if args.experiment not in orchestrator.experiments:
                logger.error(f"Unknown experiment: {args.experiment}")
                logger.info(f"Available: {list(orchestrator.experiments.keys())}")
                sys.exit(1)

            success = orchestrator.run_experiment(args.experiment)
            sys.exit(0 if success else 1)
        else:
            # Run all experiments
            orchestrator.run_all_experiments()

    except KeyboardInterrupt:
        logger.warning("\n\nExecution interrupted by user!")
        orchestrator.save_status()

    finally:
        # Generate final report
        orchestrator.generate_final_report()


if __name__ == "__main__":
    main()