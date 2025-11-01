#!/bin/bash
# ============================================================================
# Experiment Monitoring Setup Script
# ============================================================================
# This script monitors system resources during experiment execution
# to provide evidence that experiments are actually running.
#
# Usage: ./monitoring_setup.sh
# ============================================================================

echo "========================================"
echo "UPSCALE-Aware Pruning Experiment Monitor"
echo "========================================"
echo "Started at: $(date)"
echo ""

# Create monitoring directory
MONITOR_DIR="monitoring_logs"
mkdir -p $MONITOR_DIR

echo "📁 Monitoring logs will be saved to: $MONITOR_DIR"

# ============================================================================
# GPU MONITORING (if NVIDIA GPU present)
# ============================================================================
if command -v nvidia-smi &> /dev/null; then
    echo "🎮 Starting GPU monitoring..."

    # Log GPU info
    nvidia-smi > $MONITOR_DIR/gpu_info.txt

    # Continuous GPU monitoring (every 60 seconds)
    nvidia-smi --query-gpu=timestamp,name,temperature.gpu,utilization.gpu,utilization.memory,memory.total,memory.used,memory.free --format=csv -l 60 > $MONITOR_DIR/gpu_usage.csv 2>&1 &
    GPU_PID=$!
    echo "   GPU monitoring PID: $GPU_PID"
else
    echo "⚠️  No NVIDIA GPU detected - skipping GPU monitoring"
fi

# ============================================================================
# CPU AND MEMORY MONITORING
# ============================================================================
echo "💻 Starting CPU/Memory monitoring..."

# System info
echo "System Information:" > $MONITOR_DIR/system_info.txt
echo "==================" >> $MONITOR_DIR/system_info.txt
uname -a >> $MONITOR_DIR/system_info.txt
echo "" >> $MONITOR_DIR/system_info.txt
lscpu >> $MONITOR_DIR/system_info.txt
echo "" >> $MONITOR_DIR/system_info.txt
free -h >> $MONITOR_DIR/system_info.txt

# Continuous monitoring (every 60 seconds)
vmstat -t 60 > $MONITOR_DIR/system_usage.txt 2>&1 &
VMSTAT_PID=$!
echo "   System monitoring PID: $VMSTAT_PID"

# Memory usage monitoring
while true; do
    echo "$(date '+%Y-%m-%d %H:%M:%S')" >> $MONITOR_DIR/memory_usage.txt
    free -h >> $MONITOR_DIR/memory_usage.txt
    echo "---" >> $MONITOR_DIR/memory_usage.txt
    sleep 60
done &
MEM_PID=$!
echo "   Memory monitoring PID: $MEM_PID"

# ============================================================================
# DISK USAGE MONITORING
# ============================================================================
echo "💾 Starting disk monitoring..."

# Initial disk usage
df -h > $MONITOR_DIR/disk_usage_start.txt
echo "   Initial disk usage saved"

# Monitor data directory growth
while true; do
    echo "$(date '+%Y-%m-%d %H:%M:%S')" >> $MONITOR_DIR/data_dir_size.txt
    du -sh data/ 2>/dev/null >> $MONITOR_DIR/data_dir_size.txt || echo "data/ not found yet" >> $MONITOR_DIR/data_dir_size.txt
    du -sh results/ 2>/dev/null >> $MONITOR_DIR/data_dir_size.txt || echo "results/ empty" >> $MONITOR_DIR/data_dir_size.txt
    du -sh checkpoints/ 2>/dev/null >> $MONITOR_DIR/data_dir_size.txt || echo "checkpoints/ not created yet" >> $MONITOR_DIR/data_dir_size.txt
    echo "---" >> $MONITOR_DIR/data_dir_size.txt
    sleep 300  # Every 5 minutes
done &
DISK_PID=$!
echo "   Disk monitoring PID: $DISK_PID"

# ============================================================================
# PROCESS MONITORING
# ============================================================================
echo "🔄 Starting process monitoring..."

# Monitor Python processes
while true; do
    echo "$(date '+%Y-%m-%d %H:%M:%S')" >> $MONITOR_DIR/python_processes.txt
    ps aux | grep python | grep -v grep >> $MONITOR_DIR/python_processes.txt
    echo "---" >> $MONITOR_DIR/python_processes.txt
    sleep 120  # Every 2 minutes
done &
PROC_PID=$!
echo "   Process monitoring PID: $PROC_PID"

# ============================================================================
# NETWORK MONITORING (for dataset downloads)
# ============================================================================
echo "🌐 Starting network monitoring..."

# Monitor network activity
while true; do
    echo "$(date '+%Y-%m-%d %H:%M:%S')" >> $MONITOR_DIR/network_activity.txt
    netstat -i >> $MONITOR_DIR/network_activity.txt
    echo "---" >> $MONITOR_DIR/network_activity.txt
    sleep 60
done &
NET_PID=$!
echo "   Network monitoring PID: $NET_PID"

# ============================================================================
# CREATE PID FILE FOR CLEANUP
# ============================================================================
echo "GPU_PID=$GPU_PID" > $MONITOR_DIR/monitor_pids.txt
echo "VMSTAT_PID=$VMSTAT_PID" >> $MONITOR_DIR/monitor_pids.txt
echo "MEM_PID=$MEM_PID" >> $MONITOR_DIR/monitor_pids.txt
echo "DISK_PID=$DISK_PID" >> $MONITOR_DIR/monitor_pids.txt
echo "PROC_PID=$PROC_PID" >> $MONITOR_DIR/monitor_pids.txt
echo "NET_PID=$NET_PID" >> $MONITOR_DIR/monitor_pids.txt

echo ""
echo "✅ Monitoring setup complete!"
echo ""
echo "========================================"
echo "RUNNING EXPERIMENTS"
echo "========================================"
echo ""
echo "Starting experiment execution with full logging..."
echo ""

# ============================================================================
# RUN ACTUAL EXPERIMENTS
# ============================================================================
# Capture all output with timestamps
python3 run_real_experiments.py 2>&1 | while IFS= read -r line; do
    echo "$(date '+%Y-%m-%d %H:%M:%S') | $line"
done | tee $MONITOR_DIR/experiment_output.log

EXPERIMENT_EXIT_CODE=$?

# ============================================================================
# CLEANUP MONITORING
# ============================================================================
echo ""
echo "========================================"
echo "CLEANUP"
echo "========================================"
echo "Stopping monitoring processes..."

# Kill monitoring processes
kill $GPU_PID 2>/dev/null
kill $VMSTAT_PID 2>/dev/null
kill $MEM_PID 2>/dev/null
kill $DISK_PID 2>/dev/null
kill $PROC_PID 2>/dev/null
kill $NET_PID 2>/dev/null

# Final disk usage
df -h > $MONITOR_DIR/disk_usage_end.txt

# Summary statistics
echo ""
echo "========================================"
echo "MONITORING SUMMARY"
echo "========================================"
echo "Ended at: $(date)"
echo ""
echo "📊 Monitoring logs saved to: $MONITOR_DIR/"
echo ""
echo "Log files created:"
ls -lh $MONITOR_DIR/
echo ""

# Check if experiments actually ran
if [ -f "data/cifar-100-python/meta" ]; then
    echo "✅ CIFAR-100 dataset downloaded successfully"
else
    echo "❌ CIFAR-100 dataset NOT found - experiments may not have run!"
fi

if [ -d "checkpoints/experiments" ] && [ "$(ls -A checkpoints/experiments)" ]; then
    echo "✅ Checkpoints saved - experiments ran!"
    echo "Checkpoint files:"
    ls -lh checkpoints/experiments/ | head -5
else
    echo "❌ No checkpoints found - experiments did not complete!"
fi

if [ -d "results/experiments" ] && [ "$(ls -A results/experiments)" ]; then
    echo "✅ Results saved - experiments completed!"
    echo "Result files:"
    ls -lh results/experiments/
else
    echo "❌ No results found - experiments did not complete!"
fi

echo ""
echo "Experiment exit code: $EXPERIMENT_EXIT_CODE"

if [ $EXPERIMENT_EXIT_CODE -eq 0 ]; then
    echo "✅ Experiments completed successfully!"
else
    echo "❌ Experiments failed with exit code $EXPERIMENT_EXIT_CODE"
fi

echo ""
echo "========================================"
echo "Use ./analyze_monitoring_logs.sh to analyze the monitoring data"
echo "========================================"