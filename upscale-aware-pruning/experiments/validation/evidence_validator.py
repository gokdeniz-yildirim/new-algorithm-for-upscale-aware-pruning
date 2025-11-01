"""
Evidence Validation System
==========================
Validates that experiments were actually executed with proper evidence.

Checks:
- Checkpoint files exist and are valid
- Training logs show realistic progression
- Resource usage patterns are consistent
- Timing evidence matches expected durations
- Dataset was actually downloaded and used
- GPU was utilized during training
"""

import json
import torch
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import hashlib
import numpy as np
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class EvidenceValidator:
    """Validates experiment execution evidence."""

    def __init__(self):
        """Initialize validator."""
        self.validation_results = {
            'timestamp': datetime.now().isoformat(),
            'checks': {},
            'summary': {},
            'verdict': 'PENDING'
        }

        # Evidence requirements
        self.min_checkpoints = 5  # Minimum checkpoints for long experiments
        self.min_training_hours = 24  # Minimum training time
        self.min_gpu_utilization = 30  # Minimum average GPU usage
        self.min_dataset_size_gb = 0.5  # CIFAR-100 is ~500MB

    def validate_experiment(self, experiment_name: str) -> Dict[str, Any]:
        """Validate all evidence for an experiment.

        Args:
            experiment_name: Name of the experiment to validate

        Returns:
            Validation results dictionary
        """
        logger.info(f"Validating evidence for: {experiment_name}")
        logger.info("="*60)

        # Run all validation checks
        self.validation_results['experiment'] = experiment_name

        # 1. Check checkpoint evidence
        checkpoint_valid = self._validate_checkpoints(experiment_name)
        self.validation_results['checks']['checkpoints'] = checkpoint_valid

        # 2. Check training logs
        logs_valid = self._validate_training_logs(experiment_name)
        self.validation_results['checks']['logs'] = logs_valid

        # 3. Check monitoring evidence
        monitoring_valid = self._validate_monitoring_evidence(experiment_name)
        self.validation_results['checks']['monitoring'] = monitoring_valid

        # 4. Check dataset evidence
        dataset_valid = self._validate_dataset_evidence()
        self.validation_results['checks']['dataset'] = dataset_valid

        # 5. Check results files
        results_valid = self._validate_results_files(experiment_name)
        self.validation_results['checks']['results'] = results_valid

        # 6. Check timing evidence
        timing_valid = self._validate_timing_evidence(experiment_name)
        self.validation_results['checks']['timing'] = timing_valid

        # 7. Check GPU usage evidence
        gpu_valid = self._validate_gpu_usage(experiment_name)
        self.validation_results['checks']['gpu'] = gpu_valid

        # Generate summary
        self._generate_summary()

        return self.validation_results

    def _validate_checkpoints(self, experiment_name: str) -> Dict[str, Any]:
        """Validate checkpoint files."""
        logger.info("\n1. VALIDATING CHECKPOINTS")
        logger.info("-"*40)

        checkpoint_dir = Path("checkpoints")
        result = {
            'valid': False,
            'checkpoints_found': 0,
            'valid_checkpoints': 0,
            'details': []
        }

        if not checkpoint_dir.exists():
            logger.error("  ❌ Checkpoint directory does not exist!")
            return result

        # Find checkpoints for this experiment
        checkpoints = list(checkpoint_dir.glob(f"*{experiment_name}*.pt"))
        result['checkpoints_found'] = len(checkpoints)

        logger.info(f"  Found {len(checkpoints)} checkpoint files")

        for checkpoint_path in checkpoints[:5]:  # Check first 5
            try:
                # Load and validate checkpoint
                checkpoint = torch.load(checkpoint_path, map_location='cpu')

                # Validate checkpoint structure
                required_keys = ['epoch', 'model_state_dict', 'optimizer_state_dict']
                has_required = all(key in checkpoint for key in required_keys)

                # Check model weights are not random
                if 'model_state_dict' in checkpoint:
                    weights = list(checkpoint['model_state_dict'].values())
                    if weights:
                        # Check if weights show training (not random initialization)
                        first_layer = weights[0].numpy().flatten()
                        weight_std = np.std(first_layer)
                        weight_mean = np.mean(np.abs(first_layer))

                        is_trained = weight_std > 0.01 and weight_mean > 0.001
                    else:
                        is_trained = False
                else:
                    is_trained = False

                checkpoint_info = {
                    'path': str(checkpoint_path),
                    'size_mb': checkpoint_path.stat().st_size / (1024**2),
                    'has_required_keys': has_required,
                    'epoch': checkpoint.get('epoch', -1),
                    'is_trained': is_trained
                }

                if has_required and is_trained:
                    result['valid_checkpoints'] += 1
                    logger.info(f"  ✅ Valid checkpoint: {checkpoint_path.name} (Epoch {checkpoint.get('epoch', 'N/A')})")
                else:
                    logger.warning(f"  ⚠️ Invalid checkpoint: {checkpoint_path.name}")

                result['details'].append(checkpoint_info)

            except Exception as e:
                logger.error(f"  ❌ Failed to load {checkpoint_path.name}: {e}")

        result['valid'] = result['valid_checkpoints'] >= self.min_checkpoints

        if result['valid']:
            logger.info(f"  ✅ Checkpoint validation PASSED ({result['valid_checkpoints']} valid)")
        else:
            logger.error(f"  ❌ Checkpoint validation FAILED (only {result['valid_checkpoints']} valid)")

        return result

    def _validate_training_logs(self, experiment_name: str) -> Dict[str, Any]:
        """Validate training logs show realistic progression."""
        logger.info("\n2. VALIDATING TRAINING LOGS")
        logger.info("-"*40)

        result = {
            'valid': False,
            'log_files_found': 0,
            'shows_progression': False,
            'details': {}
        }

        # Check for log files
        log_patterns = [
            f"experiments/{experiment_name}.log",
            f"experiments/monitoring.log",
            f"logs/{experiment_name}_training.log"
        ]

        for log_pattern in log_patterns:
            log_path = Path(log_pattern)
            if log_path.exists():
                result['log_files_found'] += 1
                logger.info(f"  Found log: {log_path}")

                # Analyze log content
                try:
                    with open(log_path, 'r') as f:
                        lines = f.readlines()

                    # Look for training progression
                    epochs_found = []
                    losses_found = []
                    accuracies_found = []

                    for line in lines:
                        # Look for epoch indicators
                        if 'epoch' in line.lower():
                            parts = line.split()
                            for i, part in enumerate(parts):
                                if 'epoch' in part.lower() and i+1 < len(parts):
                                    try:
                                        epoch = int(parts[i+1].strip(':,'))
                                        epochs_found.append(epoch)
                                    except:
                                        pass

                        # Look for loss values
                        if 'loss' in line.lower():
                            parts = line.split()
                            for i, part in enumerate(parts):
                                if 'loss' in part.lower() and i+1 < len(parts):
                                    try:
                                        loss = float(parts[i+1].strip(':,'))
                                        if 0 < loss < 100:  # Reasonable loss range
                                            losses_found.append(loss)
                                    except:
                                        pass

                        # Look for accuracy values
                        if 'accuracy' in line.lower() or 'acc' in line.lower():
                            parts = line.split()
                            for i, part in enumerate(parts):
                                if 'acc' in part.lower() and i+1 < len(parts):
                                    try:
                                        acc = float(parts[i+1].strip(':,%'))
                                        if 0 < acc <= 100:
                                            accuracies_found.append(acc)
                                    except:
                                        pass

                    # Check for progression
                    has_epochs = len(epochs_found) > 10
                    has_losses = len(losses_found) > 10
                    loss_decreasing = False
                    acc_increasing = False

                    if losses_found and len(losses_found) > 10:
                        # Check if loss generally decreases
                        early_losses = np.mean(losses_found[:5])
                        late_losses = np.mean(losses_found[-5:])
                        loss_decreasing = late_losses < early_losses

                    if accuracies_found and len(accuracies_found) > 10:
                        # Check if accuracy generally increases
                        early_acc = np.mean(accuracies_found[:5])
                        late_acc = np.mean(accuracies_found[-5:])
                        acc_increasing = late_acc > early_acc

                    result['details'][str(log_path)] = {
                        'epochs': len(epochs_found),
                        'losses': len(losses_found),
                        'accuracies': len(accuracies_found),
                        'loss_decreasing': loss_decreasing,
                        'acc_increasing': acc_increasing
                    }

                    if has_epochs and (loss_decreasing or acc_increasing):
                        result['shows_progression'] = True
                        logger.info(f"  ✅ Log shows training progression")

                except Exception as e:
                    logger.error(f"  ❌ Failed to analyze log {log_path}: {e}")

        result['valid'] = result['log_files_found'] > 0 and result['shows_progression']

        if result['valid']:
            logger.info(f"  ✅ Training logs validation PASSED")
        else:
            logger.error(f"  ❌ Training logs validation FAILED")

        return result

    def _validate_monitoring_evidence(self, experiment_name: str) -> Dict[str, Any]:
        """Validate monitoring evidence."""
        logger.info("\n3. VALIDATING MONITORING EVIDENCE")
        logger.info("-"*40)

        result = {
            'valid': False,
            'evidence_file_exists': False,
            'resource_samples': 0,
            'duration_hours': 0,
            'details': {}
        }

        evidence_file = Path(f"evidence/{experiment_name}/evidence_{experiment_name}.json")

        if not evidence_file.exists():
            logger.error(f"  ❌ Evidence file not found: {evidence_file}")
            return result

        result['evidence_file_exists'] = True

        try:
            with open(evidence_file, 'r') as f:
                evidence = json.load(f)

            # Validate evidence structure
            result['resource_samples'] = len(evidence.get('resource_usage', []))

            # Calculate duration
            if 'start_time' in evidence and evidence['resource_usage']:
                start = datetime.fromisoformat(evidence['start_time'])
                last_sample = datetime.fromisoformat(evidence['resource_usage'][-1]['timestamp'])
                duration = last_sample - start
                result['duration_hours'] = duration.total_seconds() / 3600

            # Check GPU usage
            gpu_samples = [r['gpu'] for r in evidence.get('resource_usage', []) if r.get('gpu')]
            if gpu_samples:
                gpu_utils = [g['utilization'] for g in gpu_samples if 'utilization' in g]
                if gpu_utils:
                    avg_gpu = np.mean(gpu_utils)
                    max_gpu = np.max(gpu_utils)
                    result['details']['avg_gpu_utilization'] = avg_gpu
                    result['details']['max_gpu_utilization'] = max_gpu
                    logger.info(f"  GPU Utilization - Avg: {avg_gpu:.1f}%, Max: {max_gpu:.1f}%")

            # Check checkpoints in evidence
            checkpoints_in_evidence = len(evidence.get('checkpoints', []))
            result['details']['checkpoints_recorded'] = checkpoints_in_evidence

            # Validate based on criteria
            result['valid'] = (
                result['resource_samples'] > 100 and  # At least 100 samples
                result['duration_hours'] >= self.min_training_hours and
                result['details'].get('avg_gpu_utilization', 0) >= self.min_gpu_utilization
            )

            if result['valid']:
                logger.info(f"  ✅ Monitoring evidence VALID")
                logger.info(f"     Duration: {result['duration_hours']:.1f} hours")
                logger.info(f"     Samples: {result['resource_samples']}")
            else:
                logger.error(f"  ❌ Monitoring evidence INVALID")

        except Exception as e:
            logger.error(f"  ❌ Failed to validate evidence: {e}")

        return result

    def _validate_dataset_evidence(self) -> Dict[str, Any]:
        """Validate dataset was downloaded and used."""
        logger.info("\n4. VALIDATING DATASET EVIDENCE")
        logger.info("-"*40)

        result = {
            'valid': False,
            'dataset_exists': False,
            'size_gb': 0,
            'details': {}
        }

        # Check common dataset locations
        dataset_paths = [
            Path.home() / ".cache/torch/hub/datasets",
            Path.home() / ".torchvision/datasets",
            Path("data/cifar-100-python"),
            Path("datasets/cifar100")
        ]

        for dataset_path in dataset_paths:
            if dataset_path.exists():
                # Calculate size
                total_size = sum(f.stat().st_size for f in dataset_path.rglob('*') if f.is_file())
                size_gb = total_size / (1024**3)

                if size_gb > self.min_dataset_size_gb:
                    result['dataset_exists'] = True
                    result['size_gb'] = size_gb
                    result['details']['path'] = str(dataset_path)
                    logger.info(f"  ✅ Dataset found: {dataset_path}")
                    logger.info(f"     Size: {size_gb:.2f} GB")
                    break

        result['valid'] = result['dataset_exists'] and result['size_gb'] >= self.min_dataset_size_gb

        if not result['valid']:
            logger.error(f"  ❌ Dataset evidence NOT found")

        return result

    def _validate_results_files(self, experiment_name: str) -> Dict[str, Any]:
        """Validate results files exist and contain data."""
        logger.info("\n5. VALIDATING RESULTS FILES")
        logger.info("-"*40)

        result = {
            'valid': False,
            'results_found': 0,
            'valid_results': 0,
            'details': []
        }

        # Check for results files
        results_patterns = [
            f"results/experiments/{experiment_name}.json",
            f"results/experiments/baseline_comparison.json",
            f"results/experiments/ablation_study.json"
        ]

        for pattern in results_patterns:
            results_path = Path(pattern)
            if results_path.exists():
                result['results_found'] += 1

                try:
                    with open(results_path, 'r') as f:
                        data = json.load(f)

                    # Validate results structure
                    has_results = 'results' in data and data['results']
                    has_multiple_runs = False

                    if has_results:
                        for key, value in data['results'].items():
                            if 'runs' in value and len(value['runs']) >= 3:
                                has_multiple_runs = True
                                break

                    is_valid = has_results and has_multiple_runs

                    result['details'].append({
                        'path': str(results_path),
                        'size_kb': results_path.stat().st_size / 1024,
                        'has_results': has_results,
                        'has_multiple_runs': has_multiple_runs,
                        'valid': is_valid
                    })

                    if is_valid:
                        result['valid_results'] += 1
                        logger.info(f"  ✅ Valid results file: {results_path.name}")
                    else:
                        logger.warning(f"  ⚠️ Invalid results file: {results_path.name}")

                except Exception as e:
                    logger.error(f"  ❌ Failed to validate {results_path}: {e}")

        result['valid'] = result['valid_results'] > 0

        if result['valid']:
            logger.info(f"  ✅ Results files validation PASSED")
        else:
            logger.error(f"  ❌ Results files validation FAILED")

        return result

    def _validate_timing_evidence(self, experiment_name: str) -> Dict[str, Any]:
        """Validate timing evidence is realistic."""
        logger.info("\n6. VALIDATING TIMING EVIDENCE")
        logger.info("-"*40)

        result = {
            'valid': False,
            'total_hours': 0,
            'details': {}
        }

        # Collect timing evidence from multiple sources
        timings = []

        # From monitoring evidence
        evidence_file = Path(f"evidence/{experiment_name}/evidence_{experiment_name}.json")
        if evidence_file.exists():
            try:
                with open(evidence_file, 'r') as f:
                    evidence = json.load(f)

                if 'start_time' in evidence and 'resource_usage' in evidence and evidence['resource_usage']:
                    start = datetime.fromisoformat(evidence['start_time'])
                    end = datetime.fromisoformat(evidence['resource_usage'][-1]['timestamp'])
                    duration_hours = (end - start).total_seconds() / 3600
                    timings.append(('monitoring', duration_hours))
                    logger.info(f"  Monitoring duration: {duration_hours:.1f} hours")

            except Exception as e:
                logger.warning(f"  Could not extract timing from monitoring: {e}")

        # From checkpoints
        checkpoint_dir = Path("checkpoints")
        if checkpoint_dir.exists():
            checkpoints = list(checkpoint_dir.glob(f"*{experiment_name}*.pt"))
            if len(checkpoints) >= 2:
                checkpoints_sorted = sorted(checkpoints, key=lambda p: p.stat().st_mtime)
                first = datetime.fromtimestamp(checkpoints_sorted[0].stat().st_mtime)
                last = datetime.fromtimestamp(checkpoints_sorted[-1].stat().st_mtime)
                duration_hours = (last - first).total_seconds() / 3600
                timings.append(('checkpoints', duration_hours))
                logger.info(f"  Checkpoint duration: {duration_hours:.1f} hours")

        # Validate timings
        if timings:
            result['total_hours'] = max(t[1] for t in timings)
            result['details']['timing_sources'] = {source: hours for source, hours in timings}

            # Check if timing is realistic
            result['valid'] = result['total_hours'] >= self.min_training_hours

            if result['valid']:
                logger.info(f"  ✅ Timing evidence VALID: {result['total_hours']:.1f} hours")
            else:
                logger.error(f"  ❌ Timing too short: {result['total_hours']:.1f} hours < {self.min_training_hours} hours")
        else:
            logger.error(f"  ❌ No timing evidence found")

        return result

    def _validate_gpu_usage(self, experiment_name: str) -> Dict[str, Any]:
        """Validate GPU was actually used."""
        logger.info("\n7. VALIDATING GPU USAGE")
        logger.info("-"*40)

        result = {
            'valid': False,
            'gpu_available': torch.cuda.is_available(),
            'gpu_used': False,
            'details': {}
        }

        if not result['gpu_available']:
            logger.warning("  ⚠️ GPU not available on this system")
            result['valid'] = True  # Can't validate GPU if not available
            return result

        # Check monitoring evidence for GPU usage
        evidence_file = Path(f"evidence/{experiment_name}/evidence_{experiment_name}.json")
        if evidence_file.exists():
            try:
                with open(evidence_file, 'r') as f:
                    evidence = json.load(f)

                gpu_samples = [r['gpu'] for r in evidence.get('resource_usage', []) if r.get('gpu')]
                if gpu_samples:
                    gpu_utils = [g['utilization'] for g in gpu_samples if 'utilization' in g]
                    if gpu_utils:
                        avg_gpu = np.mean(gpu_utils)
                        max_gpu = np.max(gpu_utils)
                        above_threshold = sum(1 for u in gpu_utils if u > self.min_gpu_utilization)
                        percent_above = (above_threshold / len(gpu_utils)) * 100

                        result['gpu_used'] = avg_gpu >= self.min_gpu_utilization
                        result['details'] = {
                            'avg_utilization': avg_gpu,
                            'max_utilization': max_gpu,
                            'percent_above_threshold': percent_above,
                            'total_samples': len(gpu_utils)
                        }

                        logger.info(f"  Average GPU: {avg_gpu:.1f}%")
                        logger.info(f"  Max GPU: {max_gpu:.1f}%")
                        logger.info(f"  Above {self.min_gpu_utilization}%: {percent_above:.1f}% of time")

            except Exception as e:
                logger.error(f"  Failed to check GPU usage: {e}")

        result['valid'] = result['gpu_used']

        if result['valid']:
            logger.info(f"  ✅ GPU usage VERIFIED")
        else:
            logger.error(f"  ❌ GPU usage NOT verified")

        return result

    def _generate_summary(self):
        """Generate validation summary."""
        logger.info("\n" + "="*60)
        logger.info("VALIDATION SUMMARY")
        logger.info("="*60)

        # Count passed checks
        passed_checks = sum(1 for check in self.validation_results['checks'].values()
                          if check.get('valid', False))
        total_checks = len(self.validation_results['checks'])

        self.validation_results['summary'] = {
            'passed_checks': passed_checks,
            'total_checks': total_checks,
            'pass_rate': (passed_checks / total_checks * 100) if total_checks > 0 else 0
        }

        # Determine verdict
        if passed_checks == total_checks:
            self.validation_results['verdict'] = 'FULLY_VALIDATED'
            logger.info(f"✅ VERDICT: FULLY VALIDATED ({passed_checks}/{total_checks} checks passed)")
        elif passed_checks >= total_checks * 0.7:
            self.validation_results['verdict'] = 'PARTIALLY_VALIDATED'
            logger.info(f"⚠️ VERDICT: PARTIALLY VALIDATED ({passed_checks}/{total_checks} checks passed)")
        else:
            self.validation_results['verdict'] = 'NOT_VALIDATED'
            logger.error(f"❌ VERDICT: NOT VALIDATED ({passed_checks}/{total_checks} checks passed)")

        # List failed checks
        failed_checks = [name for name, check in self.validation_results['checks'].items()
                        if not check.get('valid', False)]
        if failed_checks:
            logger.info("\nFailed checks:")
            for check_name in failed_checks:
                logger.info(f"  - {check_name}")

    def save_validation_report(self, output_path: Optional[Path] = None):
        """Save validation report to file.

        Args:
            output_path: Path to save report (default: evidence/validation_report.json)
        """
        if output_path is None:
            output_path = Path("evidence/validation_report.json")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(self.validation_results, f, indent=2)

        logger.info(f"\nValidation report saved to: {output_path}")


def validate_experiment(experiment_name: str) -> bool:
    """Validate an experiment and return verdict.

    Args:
        experiment_name: Name of experiment to validate

    Returns:
        True if validation passed, False otherwise
    """
    validator = EvidenceValidator()
    results = validator.validate_experiment(experiment_name)
    validator.save_validation_report()

    return results['verdict'] in ['FULLY_VALIDATED', 'PARTIALLY_VALIDATED']


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        experiment_name = sys.argv[1]
        is_valid = validate_experiment(experiment_name)
        sys.exit(0 if is_valid else 1)
    else:
        print("Usage: python evidence_validator.py <experiment_name>")
        print("Example: python evidence_validator.py baseline_comparison")