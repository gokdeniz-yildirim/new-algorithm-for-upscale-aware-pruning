# ResNet50 CIFAR-100 Training Pipeline

Production-ready training script for ResNet50 on CIFAR-100 dataset with CUDA acceleration.

## Overview

This training pipeline provides a fully functional implementation for training ResNet50 from scratch on CIFAR-100 dataset. The script is designed for research experiments requiring a trained baseline model for pruning and compression studies.

## Model Specifications

**Architecture**: ResNet50 (adapted for CIFAR-100)
- Input size: 32×32×3 (CIFAR-100 images)
- Modifications for small images:
  - First conv layer: 7×7 stride 2 → 3×3 stride 1
  - MaxPool removed (too aggressive for 32×32)
  - Final FC layer: 1000 → 100 classes
- Total parameters: ~23.5M (trainable)

## Dataset

**CIFAR-100**
- Training samples: 50,000
- Test samples: 10,000
- Classes: 100 fine-grained categories
- Normalization: mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761]

**Data Augmentation** (Training only):
- RandomCrop(32, padding=4)
- RandomHorizontalFlip()
- ToTensor + Normalization

## Training Configuration

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| Epochs | 50 | Standard for CIFAR-100 |
| Batch size | 128 | Balance speed/memory |
| Learning rate | 0.1 | Standard SGD init |
| Optimizer | SGD | momentum=0.9, weight_decay=5e-4 |
| Scheduler | CosineAnnealingLR | Smooth convergence |
| Seed | 42 | Reproducibility |

## Expected Results

Based on standard ResNet50 CIFAR-100 benchmarks:

| Metric | Expected Range | Notes |
|--------|----------------|-------|
| Top-1 Accuracy | 75-78% | After 50 epochs |
| Training Time | 2-4 hours | On single GPU (V100/A100) |
| Final Model Size | ~90 MB | FP32 checkpoint |

**Note**: Actual results may vary based on hardware, random seed, and implementation details.

## Directory Structure

```
model_training/
├── train_resnet50_cifar100.py  # Main training script
├── test_cuda.py                # CUDA validation script
├── README.md                   # This file
├── EXECUTION_INSTRUCTIONS.md   # Step-by-step guide
├── checkpoints/                # Saved models (created automatically)
│   ├── best_model.pth         # Best validation accuracy
│   ├── final_model.pth        # Final epoch
│   └── checkpoint_epoch_*.pth # Periodic checkpoints
├── logs/                       # Training logs (created automatically)
│   └── training_history.txt   # CSV format logs
└── data/                       # CIFAR-100 dataset (auto-downloaded)
    └── cifar-100-python/      # Dataset files
```

## Checkpoint Format

Each checkpoint contains:
```python
{
    'epoch': int,                    # Epoch number
    'model_state_dict': OrderedDict, # Model weights
    'optimizer_state_dict': dict,    # Optimizer state
    'scheduler_state_dict': dict,    # LR scheduler state
    'test_acc': float,              # Test accuracy
    'test_loss': float,             # Test loss
}
```

## Requirements

### Hardware
- **REQUIRED**: NVIDIA GPU with CUDA support
  - Minimum: 8GB GPU memory (e.g., GTX 1080, RTX 2070)
  - Recommended: 16GB+ GPU memory (e.g., V100, A100, RTX 3090)
- **Storage**: ~5GB free space (dataset + checkpoints)

### Software
- Python ≥ 3.8
- PyTorch ≥ 2.0 with CUDA
- torchvision
- CUDA drivers matching PyTorch CUDA version

## Quick Start

### 1. Validate Environment
```bash
python test_cuda.py
```
Expected output: All tests pass with ✅

### 2. Run Training
```bash
python train_resnet50_cifar100.py
```

### 3. Monitor Progress
Training outputs real-time metrics:
- Batch progress (every 50 batches)
- Epoch summary (train + test metrics)
- Best model saves automatically
- Periodic checkpoints (every 5 epochs)

## Output Files

### Checkpoints
- `checkpoints/best_model.pth`: Model with highest test accuracy
- `checkpoints/final_model.pth`: Model at epoch 50
- `checkpoints/checkpoint_epoch_{5,10,15,...}.pth`: Periodic saves

### Logs
- `logs/training_history.txt`: CSV format training history
  - Columns: epoch, train_loss, train_acc, test_loss, test_acc, lr

## Loading Trained Models

```python
import torch
import torchvision.models as models

# Create model
model = models.resnet50(weights=None)
model.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
model.maxpool = torch.nn.Identity()
model.fc = torch.nn.Linear(model.fc.in_features, 100)

# Load checkpoint
checkpoint = torch.load('checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"Loaded model from epoch {checkpoint['epoch']}")
print(f"Test accuracy: {checkpoint['test_acc']:.2f}%")
```

## Resuming Training

To resume from a checkpoint:

```python
# In train_resnet50_cifar100.py, add before training loop:
checkpoint = torch.load('checkpoints/checkpoint_epoch_25.pth')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
start_epoch = checkpoint['epoch'] + 1
```

## Performance Optimization Tips

1. **Batch Size**: Increase if GPU memory allows (128 → 256)
2. **Workers**: Adjust `NUM_WORKERS` based on CPU cores
3. **Mixed Precision**: Add `torch.cuda.amp` for faster training
4. **Pin Memory**: Already enabled for CUDA

## Troubleshooting

### Issue: Out of Memory (OOM)
**Solution**: Reduce batch size in config
```python
BATCH_SIZE = 64  # or 32
```

### Issue: Slow Training
**Check**:
- CUDA is being used (check logs)
- NUM_WORKERS matches CPU cores
- Data is on SSD (not HDD)

### Issue: Low Accuracy
**Possible Causes**:
- Insufficient training (increase epochs)
- Data augmentation disabled
- Learning rate too high/low

### Issue: CUDA Not Available
**Fix**:
```bash
# Check CUDA installation
nvidia-smi

# Check PyTorch CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## Research Usage

This trained model is designed as a baseline for:
- **Pruning experiments**: UPSCALE-Aware, LAMP, FPGM, HRank
- **Compression studies**: Quantization, knowledge distillation
- **Architecture search**: NAS baseline comparison

## Citation

If you use this training pipeline in your research, please cite:

```bibtex
@misc{upscale_aware_pruning_2024,
  title={UPSCALE-Aware Pruning: Structure-Aware Neural Network Compression},
  author={UPSCALE-Aware Pruning Research Team},
  year={2024},
  howpublished={\\url{https://github.com/...}}
}
```

## License

MIT License - See project root for details.

## Contact

For questions or issues, please open a GitHub issue or contact the research team.

---

**Version**: 1.0.0
**Last Updated**: 2025-10-29
**Status**: Production Ready ✅
