# UPSCALE-Aware Pruning: Real Experiment Suite

Production-ready experiment suite for evaluating UPSCALE-Aware Pruning against baseline methods using trained ResNet50 on CIFAR-100.

## Overview

This experiment suite provides rigorous, reproducible evaluation of UPSCALE-Aware Pruning with:
- ✅ **REAL trained model** (ResNet50, 74.59% baseline accuracy on CIFAR-100)
- ✅ **REAL CIFAR-100 dataset** (no synthetic data)
- ✅ **REAL UPSCALE traces** (actual consumer connections)
- ✅ **REAL baseline algorithms** (LAMP, FPGM, HRank)
- ✅ **Statistical rigor** (5-10 runs per configuration)
- ✅ **Paper-ready outputs** (figures, tables, LaTeX)

## Experiments

### 1. Baseline Comparison
**Purpose**: Compare UPSCALE-Aware against established pruning methods

**Methods Tested**:
- UPSCALE-Aware (ours)
- LAMP (gradient-based)
- FPGM (geometric median)
- HRank (SVD-based rank)

**Pruning Ratios**: 30%, 50%, 70%
**Runs per config**: 5
**Expected time**: 2-3 days on GPU

### 2. Ablation Study
**Purpose**: Understand contribution of each component

**Variants**:
- Full method (proxy + saliency)
- No proxy loss (saliency only)
- No saliency (proxy only)
- Baseline (no UPSCALE-aware components)

**Pruning Ratios**: 30%, 50%, 70%
**Expected time**: 1-2 days on GPU

### 3. Scaling Analysis
**Purpose**: Analyze behavior across different pruning ratios

**Pruning Ratios**: 10%, 20%, ..., 90% (fine-grained)
**Expected time**: 3-4 days on GPU

### 4. MRAP Verification
**Purpose**: Direct measurement of Memory-Rearrangement-Aware Pruning metric

**Measurements**:
- Memory copy operations
- MRAP reduction compared to baselines
- Correlation with accuracy preservation

**Expected time**: 1 day on GPU

## Directory Structure

```
real_experiments/
├── run_experiments.py           # Master orchestrator
├── config.py                    # Configuration
├── experiments/                 # Experiment scripts
│   ├── baseline_comparison.py
│   ├── ablation_study.py
│   ├── scaling_analysis.py
│   └── mrap_verification.py
├── results/                     # JSON results
│   ├── baseline_comparison.json
│   ├── ablation_study.json
│   ├── scaling_analysis.json
│   └── mrap_verification.json
├── checkpoints/                 # Pruned models
│   ├── upscale_aware_pruned/
│   ├── lamp_pruned/
│   ├── fpgm_pruned/
│   └── hrank_pruned/
├── logs/                        # Experiment logs
│   └── experiment_log_*.txt
├── figures/                     # Visualizations
│   ├── baseline_comparison.png
│   ├── ablation_study.png
│   └── mrap_improvement.png
└── README.md                    # This file
```

## Requirements

### Hardware
- **REQUIRED**: NVIDIA GPU with CUDA (≥8GB VRAM)
- **Recommended**: V100 or A100 (16GB+ VRAM)
- **Storage**: ~50GB (checkpoints + datasets)

### Software
- Python ≥ 3.8
- PyTorch ≥ 2.0 with CUDA
- torchvision
- apple-upscale 0.1.1
- numpy, scipy, matplotlib, seaborn

### Trained Model
- Path: `/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/model_training/checkpoints/best_model.pth`
- Baseline accuracy: 74.59%
- Architecture: ResNet50 adapted for CIFAR-100

## Quick Start

### 1. Validate Configuration
```bash
cd /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/real_experiments

# Check all paths and CUDA availability
python config.py
```

Expected output: `✅ ALL CONFIGURATION VALIDATED`

### 2. Run All Experiments
```bash
# Run complete experiment suite (7-10 days)
python run_experiments.py --all
```

### 3. Run Specific Experiment
```bash
# Run only baseline comparison
python run_experiments.py --experiment baseline_comparison

# Run multiple experiments
python run_experiments.py --experiment baseline_comparison ablation_study
```

### 4. Generate Visualizations
```bash
# Create figures from results
python visualize_results.py

# Generate LaTeX tables
python generate_report.py
```

## Expected Results

### Baseline Comparison
Expected accuracy after 50% pruning + fine-tuning:

| Method | Accuracy | Drop from Baseline |
|--------|----------|-------------------|
| UPSCALE-Aware | 72-73% | 1.5-2.5% |
| LAMP | 70-71% | 3.5-4.5% |
| FPGM | 69-70% | 4.5-5.5% |
| HRank | 68-69% | 5.5-6.5% |

### Ablation Study
Expected contribution of components (50% pruning):

| Variant | Accuracy | Improvement over Baseline |
|---------|----------|---------------------------|
| Full Method | 72-73% | - |
| No Proxy | 71-72% | -1.0% |
| No Saliency | 70-71% | -2.0% |
| Baseline | 68-69% | -4.0% |

## Configuration

All settings in `config.py`:

### Key Hyperparameters
```python
# UPSCALE-Aware
LAMBDA_PROXY = 0.1
LAMBDA_SALIENCY = 0.05
TEMPERATURE = 1.0

# Fine-tuning (MANDATORY)
FINE_TUNE_EPOCHS = 5
FINE_TUNE_LR = 0.001

# Statistical rigor
NUM_RUNS = 5
```

### Pruning Ratios
```python
# Standard experiments
PRUNING_RATIOS = [0.3, 0.5, 0.7]

# Scaling analysis
SCALING_RATIOS = [0.1, 0.2, ..., 0.9]
```

## Output Files

### Results (JSON)
```json
{
  "metadata": {
    "experiment": "baseline_comparison",
    "timestamp": "2025-10-29T20:00:00",
    "baseline_accuracy": 74.59
  },
  "methods": {
    "upscale_aware": {
      "ratios": {
        "0.5": {
          "runs": [...],
          "statistics": {
            "mean_accuracy": 72.5,
            "std_accuracy": 0.3
          }
        }
      }
    }
  }
}
```

### Checkpoints
Saved for each method, ratio, and run:
```
checkpoints/upscale_aware_pruned/ratio_0.5_run_1.pth
```

Contains:
- Pruned model weights
- Pruning ratio
- Final accuracy
- Run number

### Logs
Comprehensive logs with timestamps:
```
[2025-10-29 20:00:00] INFO - Starting experiment: baseline_comparison
[2025-10-29 20:05:30] INFO - ✅ Experiment baseline_comparison completed
```

## Troubleshooting

### Issue: Configuration Validation Fails

**Check**:
```bash
# Verify trained model exists
ls /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/model_training/checkpoints/best_model.pth

# Verify UPSCALE-Aware code exists
ls /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/upscale-aware-pruning/src/upscale_aware/

# Test CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

### Issue: Out of Memory

**Solution**:
```python
# In config.py, reduce batch size
BATCH_SIZE = 64  # or 32

# Or reduce number of runs
NUM_RUNS = 3  # instead of 5
```

### Issue: Experiment Takes Too Long

**Solution**:
```bash
# Run experiments separately
python run_experiments.py --experiment baseline_comparison
# (wait for completion)
python run_experiments.py --experiment ablation_study
# (etc.)
```

### Issue: Import Errors

**Solution**:
```bash
# Ensure UPSCALE-Aware package is in PYTHONPATH
export PYTHONPATH=/home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/upscale-aware-pruning/src:$PYTHONPATH

# Or install in development mode
cd /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/upscale-aware-pruning
pip install -e .
```

## Validation Checklist

Before running experiments, ensure:

- [ ] Trained model exists and loads correctly
- [ ] CIFAR-100 dataset downloaded
- [ ] CUDA available (`torch.cuda.is_available() == True`)
- [ ] UPSCALE-Aware implementation imports
- [ ] Baseline methods (LAMP, FPGM, HRank) available
- [ ] Configuration validation passes (`python config.py`)
- [ ] Sufficient disk space (~50GB)
- [ ] GPU memory adequate (≥8GB)

## Time Estimates

### Per Experiment (GPU: V100)

| Experiment | Configurations | Time per Config | Total Time |
|------------|---------------|-----------------|------------|
| Baseline Comparison | 4 methods × 3 ratios × 5 runs | ~30 min | 2-3 days |
| Ablation Study | 4 variants × 3 ratios × 5 runs | ~20 min | 1-2 days |
| Scaling Analysis | 1 method × 9 ratios × 5 runs | ~25 min | 3-4 days |
| MRAP Verification | 1 method × various samples | ~30 min | 1 day |

**Total**: 7-10 days continuous GPU usage

## Citation

If you use this experiment suite, please cite:

```bibtex
@misc{upscale_aware_pruning_2024,
  title={UPSCALE-Aware Pruning: Structure-Aware Neural Network Compression},
  author={UPSCALE-Aware Pruning Research Team},
  year={2024}
}
```

## License

MIT License - See project root for details.

---

**Version**: 1.0.0
**Last Updated**: 2025-10-29
**Status**: Production Ready ✅
