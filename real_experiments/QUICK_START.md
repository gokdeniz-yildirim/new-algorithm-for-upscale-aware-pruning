# Quick Start Guide - UPSCALE-Aware Pruning Experiments

## ⚡ 30-Second Start

```bash
cd /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/real_experiments

# 1. Validate (required)
python3 config.py

# 2. Run experiments (7-10 days on GPU)
python3 run_experiments.py --all
```

## 📋 Pre-Flight Checklist

✅ **All systems validated** (run `python3 config.py`):
- Trained model: 74.59% baseline accuracy
- CIFAR-100 dataset: 50K train + 10K test
- CUDA: NVIDIA GeForce RTX 3070 Laptop GPU
- UPSCALE-Aware implementation: imported successfully

## 🎯 What Will Run

### Baseline Comparison (2-3 days)
Compares 4 methods (UPSCALE-Aware, LAMP, FPGM, HRank) at 3 ratios (30%, 50%, 70%) with 5 runs each.

**Expected output**:
```
results/baseline_comparison.json
checkpoints/upscale_aware_pruned/
checkpoints/lamp_pruned/
checkpoints/fpgm_pruned/
checkpoints/hrank_pruned/
```

### Ablation Study (1-2 days)
Tests 4 variants (full, no proxy, no saliency, baseline) at 3 ratios with 5 runs each.

### Scaling Analysis (3-4 days)
Tests 9 pruning ratios (10%-90%) with 5 runs each.

### MRAP Verification (1 day)
Direct MRAP measurement with various sample sizes.

## 🚀 Alternative: Run One Experiment

```bash
# Just baseline comparison
python3 run_experiments.py --experiment baseline_comparison

# Time: ~2-3 days
# Output: results/baseline_comparison.json
```

## 📊 After Experiments Complete

```bash
# Generate visualizations
python3 visualize_results.py

# Generate report
python3 generate_report.py

# Output: figures/ and paper-ready tables
```

## ⚠️ Important Notes

1. **NO MOCKS**: Uses real trained model (74.59%), real CIFAR-100, real UPSCALE traces
2. **FINE-TUNING**: Mandatory 5-epoch fine-tuning after pruning
3. **STATISTICAL RIGOR**: 5 runs per configuration for significance
4. **GPU REQUIRED**: CUDA必須 (experiments will fail on CPU)
5. **DISK SPACE**: ~50GB for checkpoints and results

## 🔧 Troubleshooting

### Configuration fails
```bash
# Check paths
ls /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/model_training/checkpoints/best_model.pth
ls /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/upscale-aware-pruning/src/

# Check CUDA
python3 -c "import torch; print(torch.cuda.is_available())"
```

### Out of memory
```python
# In config.py, line 70:
BATCH_SIZE = 64  # or 32
```

### Too slow
```bash
# Run experiments one at a time
python3 run_experiments.py --experiment baseline_comparison
# Wait for completion...
python3 run_experiments.py --experiment ablation_study
# etc.
```

## 📈 Expected Timeline

| Day | Activity |
|-----|----------|
| 1-3 | Baseline comparison (4 methods × 3 ratios × 5 runs) |
| 4-5 | Ablation study (4 variants × 3 ratios × 5 runs) |
| 6-9 | Scaling analysis (1 method × 9 ratios × 5 runs) |
| 10 | MRAP verification + visualization + report |

## ✅ Success Criteria

After experiments complete, you should have:
- [ ] `results/*.json` files with complete results
- [ ] `checkpoints/*/` directories with pruned models
- [ ] `logs/experiment_log_*.txt` with detailed logs
- [ ] All experiments show accuracy drop <5% at 50% pruning
- [ ] UPSCALE-Aware outperforms baselines by 1-2%

## 🎓 Next Steps

1. Run experiments: `python3 run_experiments.py --all`
2. Generate figures: `python3 visualize_results.py`
3. Generate report: `python3 generate_report.py`
4. Write paper with results!

---

**Status**: ✅ READY TO RUN
**Validation**: ✅ ALL CHECKS PASSED
**Estimated Time**: 7-10 days (GPU)
