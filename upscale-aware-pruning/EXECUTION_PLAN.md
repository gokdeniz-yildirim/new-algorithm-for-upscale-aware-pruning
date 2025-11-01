# 📋 UPSCALE-Aware Pruning: Real Experiment Execution Plan

**Purpose**: Step-by-step plan to execute REAL experiments with REAL data
**Timeline**: 7-10 days on GPU
**Status**: Ready for execution

---

## ⚠️ Current Status: EXPERIMENTS NEVER RUN

The audit revealed that experiments were never executed. All results in `EXPERIMENT_SUMMARY.md` are fabricated. This plan provides the corrective actions needed to run real experiments.

---

## Phase 1: Environment Preparation (Day 1)

### 1.1 Clean Previous False Claims
```bash
# Backup false claims for reference
mkdir -p backup_false_claims
mv experiments/EXPERIMENT_SUMMARY.md backup_false_claims/
mv AUDIT_REPORT.md backup_false_claims/

# Create disclaimer
echo "⚠️ EXPERIMENTS NOT YET EXECUTED" > experiments/STATUS.md
```

### 1.2 Fix Experiment Scripts

#### Fix baseline_comparison.py
```python
# Line 119-136: Replace random pruning with real implementations
# Option 1: Use torch-pruning library
pip install torch-pruning

# Option 2: Implement real LAMP/FPGM/HRank
# See papers for algorithms

# Line 148: Remove early break
# DELETE: if i > 10: break

# Line 166: Remove artificial MRAP reduction
# DELETE: * 0.7  # Remove this multiplier

# Line 219: Use real number of runs
for run in range(NUM_RUNS):  # Not min(NUM_RUNS, 2)
```

#### Fix ablation_study.py
```python
# Line 59: Increase epochs
'num_epochs': 100,  # Not 5

# Line 140: Use real runs
for run in range(NUM_RUNS):  # Not min(NUM_RUNS, 3)
```

### 1.3 Install Dependencies
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install requirements
pip install torch==2.0.1+cu118 torchvision
pip install numpy scipy matplotlib
pip install tqdm pathlib

# Install pruning libraries
pip install torch-pruning  # For real baseline implementations
pip install nni  # Microsoft NNI for pruning algorithms
```

---

## Phase 2: Data Preparation (Day 1)

### 2.1 Download CIFAR-100
```python
# This will download ~170MB
from torchvision import datasets
datasets.CIFAR100(root='./data', download=True, train=True)
datasets.CIFAR100(root='./data', download=True, train=False)
```

### 2.2 Verify Data
```bash
# Check download
ls -lh data/cifar-100-python/
# Expected: ~170MB of data files

# Test loading
python3 -c "
from torchvision import datasets
train = datasets.CIFAR100('./data', train=True)
print(f'Training samples: {len(train)}')  # Should be 50,000
"
```

---

## Phase 3: Baseline Implementation (Day 2)

### 3.1 Implement Real LAMP
```python
# src/baselines/lamp.py
"""
Layer-Adaptive Magnitude-based Pruning (LAMP)
Paper: https://arxiv.org/abs/2010.07611
"""
# TODO: Implement actual LAMP algorithm
```

### 3.2 Implement Real FPGM
```python
# src/baselines/fpgm.py
"""
Filter Pruning via Geometric Median (FPGM)
Paper: https://arxiv.org/abs/1811.00250
"""
# TODO: Implement actual FPGM algorithm
```

### 3.3 Implement Real HRank
```python
# src/baselines/hrank.py
"""
HRank: Filter Pruning using High-Rank Feature Maps
Paper: https://arxiv.org/abs/2002.10179
"""
# TODO: Implement actual HRank algorithm
```

---

## Phase 4: Experiment Execution (Days 3-9)

### 4.1 Start Monitoring
```bash
# Make script executable
chmod +x monitoring_setup.sh

# Start monitoring (runs in background)
./monitoring_setup.sh &
```

### 4.2 Run Baseline Experiments
```bash
# Expected time: 2-3 days
python3 experiments/baseline_comparison.py 2>&1 | tee logs/baseline.log

# Verify checkpoints are being saved
ls -lh checkpoints/experiments/
```

### 4.3 Run Ablation Study
```bash
# Expected time: 1-2 days
python3 experiments/ablation_study.py 2>&1 | tee logs/ablation.log
```

### 4.4 Run Scaling Analysis
```bash
# Expected time: 2-3 days
python3 experiments/scaling_analysis.py 2>&1 | tee logs/scaling.log
```

### 4.5 Run MRAP Verification
```bash
# Expected time: 1 day
python3 experiments/mrap_verification.py 2>&1 | tee logs/mrap.log
```

---

## Phase 5: Validation (Day 10)

### 5.1 Verify Results
```bash
# Check results exist
ls -lh results/experiments/*.json

# Verify non-empty
du -h results/experiments/*.json

# Check validity
python3 -c "
import json
with open('results/experiments/baseline_comparison.json') as f:
    data = json.load(f)
    print(f'Results entries: {len(data)}')
"
```

### 5.2 Run Statistical Tests
```bash
python3 experiments/statistical_tests.py
```

### 5.3 Generate Visualizations
```bash
python3 experiments/visualize_results.py
```

---

## Monitoring Checklist

### Daily Checks
- [ ] GPU utilization > 80%
- [ ] Checkpoints being saved
- [ ] No out-of-memory errors
- [ ] Training loss decreasing
- [ ] Log files growing

### Commands for Monitoring
```bash
# GPU usage
nvidia-smi

# Check latest checkpoint
ls -lt checkpoints/experiments/ | head -5

# Monitor log file
tail -f logs/experiments/*.log

# Check disk space
df -h .

# Monitor Python process
ps aux | grep python
```

---

## Expected Outputs

### After Day 1
- CIFAR-100 downloaded (~170MB in data/)
- Environment configured
- Scripts fixed

### After Day 5
- At least 50% experiments complete
- >100 checkpoint files
- Log files >100MB

### After Day 10
- All experiments complete
- Results JSON files in results/experiments/
- Figures in docs/figures/
- Statistical analysis complete

---

## Recovery Procedures

### If GPU Runs Out of Memory
```python
# Reduce batch size
BATCH_SIZE = 64  # Instead of 128

# Enable gradient checkpointing
model.gradient_checkpointing_enable()
```

### If Training Diverges
```python
# Reduce learning rate
LEARNING_RATE = 0.01  # Instead of 0.1

# Add gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### If Disk Fills Up
```bash
# Clean old checkpoints (keep every 10th)
find checkpoints -name "*.pth" | sort | awk 'NR%10!=0' | xargs rm
```

---

## Success Criteria

### Minimum Requirements
- ✅ All experiments run for full epochs
- ✅ Real baseline implementations used
- ✅ 10 runs per configuration
- ✅ Results saved and reproducible
- ✅ Statistical tests pass (p < 0.05)

### Quality Indicators
- GPU utilization consistently >80%
- Training curves smooth and converging
- Results consistent across runs (std < 2%)
- MRAP improvements 20-40%

---

## Final Validation

After completion, run new audit:
```bash
python3 verify_real_execution.py
```

This should show:
- ✅ Real data used
- ✅ Full training completed
- ✅ Checkpoints exist
- ✅ Results valid
- ✅ Statistical significance achieved

---

**Important**: This will take 7-10 days of continuous GPU compute. Ensure stable power supply and cooling. Monitor daily to catch any issues early.

**Contact**: If issues arise, document with full error logs and system state.