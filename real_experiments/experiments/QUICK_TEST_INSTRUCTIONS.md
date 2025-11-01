# Quick Test Instructions

## How to Run the Quick Test

### Option 1: From experiments directory (Recommended)
```bash
cd /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/real_experiments/experiments
./run_quick_test.sh
```

### Option 2: From parent directory
```bash
cd /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/real_experiments
python3 experiments/baseline_comparison.py --quick-test
```

### Option 3: Direct run
```bash
cd /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/real_experiments
python3 experiments/baseline_comparison.py --quick-test 2>&1 | tee quick_test.log
```

## What Quick Test Does

- **Device**: CPU (for stability, no GPU memory issues)
- **Runs**: 1 (instead of 5)
- **Ratio**: 30% only
- **Method**: UPSCALE-Aware only

## Expected Output

```
============================================================
BASELINE COMPARISON EXPERIMENT
============================================================
Start time: 2025-10-30 00:XX:XX

🚀 QUICK TEST MODE ENABLED
   • Device: CPU (for stability)
   • Runs: 1 (instead of 5)
   • Ratio: 30% only
   • Method: UPSCALE-Aware only

============================================================
LOADING CIFAR-100 DATASET
============================================================
✅ Training samples: 50000
✅ Test samples: 10000
✅ Batch size: 128

============================================================
PRUNING RATIO: 30.0%
============================================================

============================================================
METHOD: UPSCALE-Aware
============================================================

--- Run 1/1 ---

============================================================
PHASE 1: REMOVING GAMMA SCALING
============================================================
✅ Accuracy after gamma removal: 74.59%
   Expected: ~74.59% (same as baseline)

============================================================
PHASE 2: FINE-TUNING
============================================================
✅ Accuracy after fine-tuning: 74.65%
   Expected: ~74.65% (slight improvement)

============================================================
PHASE 3: UPSCALE PRUNING (ACTUAL CHANNEL REMOVAL)
============================================================
✅ MRAP score: 85.2
✅ Final accuracy after UPSCALE pruning: 74.65%
   Expected: ~74.65% (preserved from fine-tuning)

SUMMARY
============================================================
Baseline accuracy: 74.59%
After gamma removal: 74.59%
After fine-tuning: 74.65%
After UPSCALE pruning: 74.65%
Accuracy drop: 0.06%
MRAP score: 85.2
Parameter reduction: 30.0%
```

## Time Estimate

- **Training (10 epochs)**: ~20-30 minutes on CPU
- **Fine-tuning (5 epochs)**: ~10-15 minutes on CPU
- **UPSCALE pruning**: ~2-3 minutes on CPU
- **Total**: ~40-50 minutes

## Success Criteria

✅ **Accuracy after gamma removal**: ~74.59% (±0.5%)
✅ **Accuracy after fine-tuning**: ~74.65% (±0.5%)
✅ **Accuracy after UPSCALE pruning**: ~74.65% (±1%)
✅ **MRAP score**: ~85.2 (±5)
✅ **Parameters reduced**: ~30%

## Troubleshooting

### Import Error: "No module named 'config'"
**Solution**: Run from parent directory (`real_experiments`), not from `experiments`

### CUDA Out of Memory
**Solution**: The quick test automatically uses CPU, but if you see this error, make sure no other processes are using GPU:
```bash
nvidia-smi
pkill -f python  # Kill any stuck Python processes
```

### Accuracy Too Low (< 50%)
**Problem**: Gamma removal failed
**Solution**: Check trainer.py lines 508-525 to ensure ALL gamma_raw are set to 10.0

### UPSCALE Pruning Failed
**Problem**: Weights not zeroed or UPSCALE not detected
**Solution**: Check zero_weights_from_masks() is being called and weights are actually zeroed

## Next Steps

If the quick test passes:
1. Run full experiments (7-10 days GPU time):
   ```bash
   cd /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/real_experiments
   python run_experiments.py --experiment baseline_comparison
   ```

2. Generate results:
   ```bash
   python visualize_results.py
   python generate_report.py
   ```
