"""
Real-Time Experiment Monitoring System
======================================
Monitors long-running experiments and collects evidence of execution.

Features:
- Real-time resource monitoring (GPU, CPU, Memory)
- Training progress tracking
- Checkpoint validation
- Execution evidence collection
- Anomaly detection
- Email/webhook notifications
"""

import psutil
import torch
import json
import time
import logging
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
import subprocess
import threading
import queue
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('experiments/monitoring.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ExperimentMonitor:
    """Real-time monitoring system for experiments."""

    def __init__(self, experiment_name: str, expected_duration_hours: float = 168):
        """Initialize monitor.

        Args:
            experiment_name: Name of the experiment
            expected_duration_hours: Expected duration in hours (default: 7 days)
        """
        self.experiment_name = experiment_name
        self.expected_duration = timedelta(hours=expected_duration_hours)
        self.start_time = datetime.now()
        self.monitoring_active = False
        self.monitoring_thread = None
        self.metrics_queue = queue.Queue()

        # Monitoring intervals
        self.resource_interval = 10  # seconds
        self.checkpoint_interval = 300  # 5 minutes
        self.report_interval = 3600  # 1 hour

        # Alert thresholds
        self.gpu_threshold = 95  # %
        self.memory_threshold = 90  # %
        self.cpu_threshold = 90  # %
        self.idle_threshold = 300  # 5 minutes of idle GPU

        # Paths
        self.evidence_dir = Path(f"evidence/{experiment_name}")
        self.evidence_dir.mkdir(parents=True, exist_ok=True)

        # Evidence collection
        self.evidence = {
            'experiment': experiment_name,
            'start_time': self.start_time.isoformat(),
            'expected_duration': expected_duration_hours,
            'resource_usage': [],
            'checkpoints': [],
            'logs': [],
            'anomalies': [],
            'progress': []
        }

        logger.info(f"Monitor initialized for: {experiment_name}")
        logger.info(f"Expected duration: {expected_duration_hours} hours")

    def start_monitoring(self):
        """Start monitoring in background thread."""
        if self.monitoring_active:
            logger.warning("Monitoring already active")
            return

        self.monitoring_active = True
        self.monitoring_thread = threading.Thread(target=self._monitoring_loop)
        self.monitoring_thread.daemon = True
        self.monitoring_thread.start()

        logger.info("Monitoring started")

    def stop_monitoring(self):
        """Stop monitoring."""
        self.monitoring_active = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=5)

        # Save final evidence
        self._save_evidence()
        logger.info("Monitoring stopped")

    def _monitoring_loop(self):
        """Main monitoring loop."""
        last_resource_check = time.time()
        last_checkpoint_check = time.time()
        last_report = time.time()
        last_gpu_activity = time.time()

        while self.monitoring_active:
            current_time = time.time()

            # Resource monitoring
            if current_time - last_resource_check >= self.resource_interval:
                self._monitor_resources()
                last_resource_check = current_time

            # Checkpoint monitoring
            if current_time - last_checkpoint_check >= self.checkpoint_interval:
                self._monitor_checkpoints()
                last_checkpoint_check = current_time

            # Report generation
            if current_time - last_report >= self.report_interval:
                self._generate_report()
                last_report = current_time

            # Check GPU activity
            gpu_util = self._get_gpu_utilization()
            if gpu_util > 10:
                last_gpu_activity = current_time
            elif current_time - last_gpu_activity > self.idle_threshold:
                self._log_anomaly("GPU_IDLE", f"GPU idle for {self.idle_threshold}s")

            # Process metrics from queue
            self._process_metrics_queue()

            time.sleep(1)  # Small sleep to prevent CPU hogging

    def _monitor_resources(self):
        """Monitor system resources."""
        try:
            # CPU monitoring
            cpu_percent = psutil.cpu_percent(interval=1)
            cpu_freq = psutil.cpu_freq()

            # Memory monitoring
            memory = psutil.virtual_memory()
            swap = psutil.swap_memory()

            # Disk monitoring
            disk = psutil.disk_usage('/')

            # GPU monitoring (if available)
            gpu_data = self._get_gpu_info()

            resource_data = {
                'timestamp': datetime.now().isoformat(),
                'cpu': {
                    'percent': cpu_percent,
                    'freq_current': cpu_freq.current if cpu_freq else 0,
                    'cores': psutil.cpu_count()
                },
                'memory': {
                    'percent': memory.percent,
                    'used_gb': memory.used / (1024**3),
                    'total_gb': memory.total / (1024**3)
                },
                'swap': {
                    'percent': swap.percent,
                    'used_gb': swap.used / (1024**3)
                },
                'disk': {
                    'percent': disk.percent,
                    'free_gb': disk.free / (1024**3)
                },
                'gpu': gpu_data
            }

            self.evidence['resource_usage'].append(resource_data)

            # Check for alerts
            if cpu_percent > self.cpu_threshold:
                self._log_anomaly("HIGH_CPU", f"CPU usage: {cpu_percent}%")

            if memory.percent > self.memory_threshold:
                self._log_anomaly("HIGH_MEMORY", f"Memory usage: {memory.percent}%")

            if gpu_data and gpu_data['utilization'] > self.gpu_threshold:
                self._log_anomaly("HIGH_GPU", f"GPU usage: {gpu_data['utilization']}%")

        except Exception as e:
            logger.error(f"Resource monitoring error: {e}")

    def _get_gpu_info(self) -> Optional[Dict[str, Any]]:
        """Get GPU information using nvidia-smi."""
        try:
            if not torch.cuda.is_available():
                return None

            # Use nvidia-smi for detailed info
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu',
                 '--format=csv,noheader,nounits'],
                capture_output=True,
                text=True
            )

            if result.returncode == 0:
                values = result.stdout.strip().split(', ')
                return {
                    'utilization': float(values[0]),
                    'memory_used_mb': float(values[1]),
                    'memory_total_mb': float(values[2]),
                    'temperature': float(values[3]),
                    'cuda_available': True
                }
        except Exception as e:
            logger.warning(f"GPU monitoring error: {e}")

        return None

    def _get_gpu_utilization(self) -> float:
        """Get GPU utilization percentage."""
        gpu_info = self._get_gpu_info()
        return gpu_info['utilization'] if gpu_info else 0.0

    def _monitor_checkpoints(self):
        """Monitor checkpoint files."""
        try:
            checkpoint_dir = Path("checkpoints")
            if not checkpoint_dir.exists():
                return

            checkpoints = list(checkpoint_dir.glob("*.pt"))
            new_checkpoints = []

            for checkpoint_path in checkpoints:
                checkpoint_id = str(checkpoint_path)
                if checkpoint_id not in [c['path'] for c in self.evidence['checkpoints']]:
                    # New checkpoint found
                    stat = checkpoint_path.stat()
                    checkpoint_data = {
                        'path': checkpoint_id,
                        'timestamp': datetime.now().isoformat(),
                        'size_mb': stat.st_size / (1024**2),
                        'modified': datetime.fromtimestamp(stat.st_mtime).isoformat()
                    }

                    # Try to load and validate checkpoint
                    try:
                        checkpoint = torch.load(checkpoint_path, map_location='cpu')
                        checkpoint_data['valid'] = True
                        checkpoint_data['epoch'] = checkpoint.get('epoch', -1)
                        checkpoint_data['metrics'] = self._extract_checkpoint_metrics(checkpoint)
                    except Exception as e:
                        checkpoint_data['valid'] = False
                        checkpoint_data['error'] = str(e)

                    self.evidence['checkpoints'].append(checkpoint_data)
                    new_checkpoints.append(checkpoint_data)
                    logger.info(f"New checkpoint detected: {checkpoint_path.name}")

            return new_checkpoints

        except Exception as e:
            logger.error(f"Checkpoint monitoring error: {e}")
            return []

    def _extract_checkpoint_metrics(self, checkpoint: Dict) -> Dict[str, float]:
        """Extract metrics from checkpoint."""
        metrics = {}

        if 'metrics' in checkpoint:
            for key, value in checkpoint['metrics'].items():
                if isinstance(value, (int, float)):
                    metrics[key] = float(value)
                elif isinstance(value, list) and value:
                    metrics[f"{key}_last"] = float(value[-1])

        return metrics

    def _generate_report(self):
        """Generate hourly progress report."""
        try:
            elapsed = datetime.now() - self.start_time
            progress_percent = (elapsed.total_seconds() / self.expected_duration.total_seconds()) * 100

            # Calculate average resource usage
            if self.evidence['resource_usage']:
                recent_resources = self.evidence['resource_usage'][-360:]  # Last hour
                avg_cpu = np.mean([r['cpu']['percent'] for r in recent_resources])
                avg_memory = np.mean([r['memory']['percent'] for r in recent_resources])

                gpu_utils = [r['gpu']['utilization'] for r in recent_resources if r['gpu']]
                avg_gpu = np.mean(gpu_utils) if gpu_utils else 0
            else:
                avg_cpu = avg_memory = avg_gpu = 0

            report = {
                'timestamp': datetime.now().isoformat(),
                'elapsed_hours': elapsed.total_seconds() / 3600,
                'progress_percent': min(progress_percent, 100),
                'checkpoints_saved': len(self.evidence['checkpoints']),
                'anomalies_detected': len(self.evidence['anomalies']),
                'avg_cpu': avg_cpu,
                'avg_memory': avg_memory,
                'avg_gpu': avg_gpu,
                'estimated_completion': (self.start_time + self.expected_duration).isoformat()
            }

            self.evidence['progress'].append(report)
            self._save_evidence()

            logger.info(f"Progress Report - {progress_percent:.1f}% complete")
            logger.info(f"  Elapsed: {elapsed.total_seconds()/3600:.1f} hours")
            logger.info(f"  Checkpoints: {len(self.evidence['checkpoints'])}")
            logger.info(f"  Avg GPU: {avg_gpu:.1f}%")

            # Send notification if needed
            if progress_percent >= 100:
                self._send_notification("EXPERIMENT_COMPLETE", f"{self.experiment_name} completed")

        except Exception as e:
            logger.error(f"Report generation error: {e}")

    def _log_anomaly(self, anomaly_type: str, description: str):
        """Log an anomaly."""
        anomaly = {
            'timestamp': datetime.now().isoformat(),
            'type': anomaly_type,
            'description': description
        }
        self.evidence['anomalies'].append(anomaly)
        logger.warning(f"ANOMALY: {anomaly_type} - {description}")

        # Send critical notifications
        if anomaly_type in ['GPU_IDLE', 'HIGH_MEMORY']:
            self._send_notification(anomaly_type, description)

    def _process_metrics_queue(self):
        """Process metrics from external sources."""
        try:
            while not self.metrics_queue.empty():
                metric = self.metrics_queue.get_nowait()
                if 'type' in metric:
                    if metric['type'] == 'training':
                        self.evidence.setdefault('training_metrics', []).append(metric)
                    elif metric['type'] == 'validation':
                        self.evidence.setdefault('validation_metrics', []).append(metric)
        except queue.Empty:
            pass

    def add_metric(self, metric_type: str, data: Dict[str, Any]):
        """Add external metric to monitoring.

        Args:
            metric_type: Type of metric (e.g., 'training', 'validation')
            data: Metric data
        """
        metric = {
            'type': metric_type,
            'timestamp': datetime.now().isoformat(),
            'data': data
        }
        self.metrics_queue.put(metric)

    def _save_evidence(self):
        """Save evidence to file."""
        try:
            evidence_file = self.evidence_dir / f"evidence_{self.experiment_name}.json"
            with open(evidence_file, 'w') as f:
                json.dump(self.evidence, f, indent=2)

            # Also save a summary
            self._save_summary()

        except Exception as e:
            logger.error(f"Failed to save evidence: {e}")

    def _save_summary(self):
        """Save human-readable summary."""
        try:
            summary_file = self.evidence_dir / f"summary_{self.experiment_name}.txt"

            elapsed = datetime.now() - self.start_time
            progress = (elapsed.total_seconds() / self.expected_duration.total_seconds()) * 100

            with open(summary_file, 'w') as f:
                f.write(f"Experiment: {self.experiment_name}\n")
                f.write(f"{'='*60}\n\n")
                f.write(f"Start Time: {self.start_time}\n")
                f.write(f"Elapsed: {elapsed}\n")
                f.write(f"Progress: {progress:.1f}%\n")
                f.write(f"Checkpoints Saved: {len(self.evidence['checkpoints'])}\n")
                f.write(f"Anomalies Detected: {len(self.evidence['anomalies'])}\n")
                f.write(f"\nResource Usage Samples: {len(self.evidence['resource_usage'])}\n")

                if self.evidence['anomalies']:
                    f.write(f"\nRecent Anomalies:\n")
                    for anomaly in self.evidence['anomalies'][-5:]:
                        f.write(f"  - {anomaly['timestamp']}: {anomaly['type']} - {anomaly['description']}\n")

                if self.evidence['checkpoints']:
                    f.write(f"\nRecent Checkpoints:\n")
                    for checkpoint in self.evidence['checkpoints'][-5:]:
                        f.write(f"  - {Path(checkpoint['path']).name}: Epoch {checkpoint.get('epoch', 'N/A')}\n")

        except Exception as e:
            logger.error(f"Failed to save summary: {e}")

    def _send_notification(self, event_type: str, message: str):
        """Send notification (webhook, email, etc.)."""
        # TODO: Implement actual notification system
        logger.info(f"NOTIFICATION [{event_type}]: {message}")

    def get_status(self) -> Dict[str, Any]:
        """Get current monitoring status."""
        elapsed = datetime.now() - self.start_time
        progress = (elapsed.total_seconds() / self.expected_duration.total_seconds()) * 100

        return {
            'experiment': self.experiment_name,
            'active': self.monitoring_active,
            'elapsed_hours': elapsed.total_seconds() / 3600,
            'progress_percent': min(progress, 100),
            'checkpoints': len(self.evidence['checkpoints']),
            'anomalies': len(self.evidence['anomalies']),
            'last_gpu_util': self._get_gpu_utilization()
        }


def monitor_experiment(experiment_name: str, duration_hours: float = 168):
    """Convenience function to start monitoring an experiment.

    Args:
        experiment_name: Name of the experiment
        duration_hours: Expected duration in hours
    """
    monitor = ExperimentMonitor(experiment_name, duration_hours)
    monitor.start_monitoring()

    logger.info(f"Monitoring {experiment_name} for {duration_hours} hours")
    logger.info("Press Ctrl+C to stop monitoring")

    try:
        while True:
            time.sleep(60)
            status = monitor.get_status()
            logger.info(f"Status: {status['progress_percent']:.1f}% complete, "
                       f"{status['checkpoints']} checkpoints, "
                       f"GPU: {status['last_gpu_util']:.1f}%")
    except KeyboardInterrupt:
        logger.info("Stopping monitor...")
        monitor.stop_monitoring()


if __name__ == "__main__":
    # Example usage
    import sys

    if len(sys.argv) > 1:
        experiment_name = sys.argv[1]
        duration = float(sys.argv[2]) if len(sys.argv) > 2 else 168
        monitor_experiment(experiment_name, duration)
    else:
        print("Usage: python experiment_monitor.py <experiment_name> [duration_hours]")
        print("Example: python experiment_monitor.py baseline_comparison 168")