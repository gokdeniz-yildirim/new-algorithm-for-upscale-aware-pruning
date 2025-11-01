# Execution Instructions - ResNet50 CIFAR-100 Training

Step-by-step guide for running the training pipeline.

---

## ⚡ Quick Start (For Experienced Users)

```bash
cd /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/model_training

# Validate environment
python test_cuda.py

# Start training
python train_resnet50_cifar100.py
```

Expected time: 2-4 hours on GPU (V100/A100)

---

## 📋 Complete Step-by-Step Guide

### PHASE 1: Pre-Execution Validation

#### Step 1.1: Navigate to Directory
```bash
cd /home/gokdeniz2004/Documents/kanitlanmis_formulizasyon/model_training
```

#### Step 1.2: Verify Files Exist
```bash
ls -la
```

Expected output:
```
train_resnet50_cifar100.py
test_cuda.py
README.md
EXECUTION_INSTRUCTIONS.md
checkpoints/
logs/
data/
```

#### Step 1.3: Check Python Environment
```bash
python --version  # Should be ≥ 3.8
```

#### Step 1.4: Verify Dependencies
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}')"
python -c "import torchvision; print(f'torchvision: {torchvision.__version__}')"
```

Expected:
- PyTorch: ≥ 2.0.0
- torchvision: Compatible version

### PHASE 2: Environment Validation

#### Step 2.1: Run CUDA Test
```bash
python test_cuda.py
```

**Expected Output**:
```
============================================================
CUDA VALIDATION SCRIPT
Testing PyTorch CUDA functionality
============================================================

============================================================
1. CUDA AVAILABILITY
============================================================
CUDA Available: True
✅ CUDA is available

============================================================
2. CUDA DEVICE INFORMATION
============================================================
Number of CUDA devices: 1

Device 0: NVIDIA A100-SXM4-40GB
  - Total memory: 40.00 GB
  - Compute capability: 8.0
  - Multi-processor count: 108

Current CUDA device: 0
CUDA version: 11.8
✅ Device information retrieved successfully

[... additional tests ...]

============================================================
VALIDATION SUMMARY
============================================================
CUDA Availability: ✅ PASSED
Device Information: ✅ PASSED
CUDA Operations: ✅ PASSED
PyTorch Version: ✅ PASSED
Model Creation: ✅ PASSED

============================================================
✅ ALL TESTS PASSED - SYSTEM READY FOR TRAINING
============================================================
```

#### Step 2.2: Troubleshoot if Tests Fail

**If "CUDA not available"**:
```bash
# Check NVIDIA driver
nvidia-smi

# Check PyTorch CUDA support
python -c "import torch; print(torch.version.cuda)"

# Reinstall PyTorch with CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

**If "Out of Memory" during test**:
- Close other GPU applications
- Check GPU usage: `nvidia-smi`

### PHASE 3: Training Execution

#### Step 3.1: Start Training
```bash
python train_resnet50_cifar100.py
```

#### Step 3.2: Understand the Output

**Startup Logs**:
```
============================================================
RESNET50 CIFAR-100 TRAINING
============================================================
Start time: 2025-10-29 14:30:00

============================================================
DEVICE CONFIGURATION
============================================================
CUDA available: True
CUDA device: NVIDIA A100-SXM4-40GB
CUDA version: 11.8
PyTorch version: 2.0.1
Selected device: cuda

✓ Random seed set to 42

============================================================
LOADING CIFAR-100 DATASET
============================================================
Downloading/loading CIFAR-100 to ./data...
✓ Training samples: 50000
✓ Test samples: 10000
✓ Batch size: 128
✓ Training batches: 391
✓ Test batches: 79

============================================================
CREATING RESNET50 MODEL
============================================================
✓ Model: ResNet50 (adapted for CIFAR-100)
✓ Input size: 32x32x3
✓ Output classes: 100
✓ Total parameters: 23,528,164
✓ Trainable parameters: 23,528,164
✓ Device: cuda
```

**Training Progress** (per epoch):
```
Epoch [1/50]
------------------------------------------------------------
  Batch [50/391] | Loss: 4.5623 | Acc: 1.56%
  Batch [100/391] | Loss: 4.4821 | Acc: 2.34%
  Batch [150/391] | Loss: 4.3567 | Acc: 3.89%
  [...]
  Train Time: 124.52s | Loss: 4.1234 | Acc: 5.67%
  Test Loss: 3.9876 | Test Acc: 8.45%
  Learning Rate: 0.099500
  ✓ Best model saved! (Acc: 8.45%)
```

**Checkpoint Saves**:
```
Epoch [5/50]
[...]
  ✓ Checkpoint saved (epoch 5)

Epoch [10/50]
[...]
  ✓ Checkpoint saved (epoch 10)
```

#### Step 3.3: Monitor Training

**Option 1: Watch Logs in Real-Time**
```bash
# In another terminal
tail -f logs/training_history.txt
```

**Option 2: Check GPU Usage**
```bash
# Monitor GPU utilization
watch -n 1 nvidia-smi
```

Expected GPU usage: 80-95% during training

**Option 3: Parse Training History**
```bash
# View last 10 epochs
tail -10 logs/training_history.txt
```

### PHASE 4: Post-Training Verification

#### Step 4.1: Check Training Completion

**Expected Final Output**:
```
============================================================
TRAINING COMPLETE
============================================================
End time: 2025-10-29 18:45:00
Best test accuracy: 76.84%
Final test accuracy: 75.23%

Saved files:
  - ./checkpoints/best_model.pth
  - ./checkpoints/final_model.pth
  - ./logs/training_history.txt
============================================================
```

#### Step 4.2: Verify Output Files

```bash
# Check checkpoints
ls -lh checkpoints/

# Expected files:
# best_model.pth          (~90 MB)
# final_model.pth         (~90 MB)
# checkpoint_epoch_5.pth  (~90 MB)
# checkpoint_epoch_10.pth (~90 MB)
# [...]
```

```bash
# Check logs
cat logs/training_history.txt

# Expected format:
# epoch,train_loss,train_acc,test_loss,test_acc,lr
# 1,4.1234,5.67,3.9876,8.45,0.099500
# 2,3.8765,12.34,3.6543,15.67,0.098900
# [...]
```

#### Step 4.3: Validate Model Loading

```bash
python -c "
import torch
checkpoint = torch.load('checkpoints/best_model.pth')
print(f'Epoch: {checkpoint[\"epoch\"]}')
print(f'Test Accuracy: {checkpoint[\"test_acc\"]:.2f}%')
print(f'Test Loss: {checkpoint[\"test_loss\"]:.4f}')
"
```

Expected output:
```
Epoch: 47
Test Accuracy: 76.84%
Test Loss: 0.9234
```

### PHASE 5: Using the Trained Model

#### Step 5.1: Load Model for Inference

```python
import torch
import torch.nn as nn
import torchvision.models as models

# Create model architecture
model = models.resnet50(weights=None)
model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
model.maxpool = nn.Identity()
model.fc = nn.Linear(model.fc.in_features, 100)

# Load trained weights
checkpoint = torch.load('checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model = model.cuda()
model.eval()

print(f"✅ Model loaded from epoch {checkpoint['epoch']}")
print(f"   Test accuracy: {checkpoint['test_acc']:.2f}%")
```

#### Step 5.2: Run Inference

```python
import torchvision.transforms as transforms
from PIL import Image

# CIFAR-100 normalization
transform = transforms.Compose([
    transforms.Resize(32),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.5071, 0.4867, 0.4408],
        std=[0.2675, 0.2565, 0.2761]
    )
])

# Load and preprocess image
image = Image.open('example.jpg')
input_tensor = transform(image).unsqueeze(0).cuda()

# Inference
with torch.no_grad():
    output = model(input_tensor)
    probabilities = torch.softmax(output, dim=1)
    predicted_class = output.argmax(dim=1).item()
    confidence = probabilities[0, predicted_class].item()

print(f"Predicted class: {predicted_class}")
print(f"Confidence: {confidence:.2%}")
```

#### Step 5.3: Use for Pruning Experiments

```python
# Example: UPSCALE-Aware Pruning
from upscale import MaskingManager, PruningManager

# Load trained model
model = load_trained_model('checkpoints/best_model.pth')

# Apply pruning
mm = MaskingManager(model)
mm.importance('lamp').mask(amount=0.5)

pm = PruningManager(model)
pm.compute([sample_input]).prune()

# Fine-tune pruned model
fine_tune(model, train_loader, epochs=5)
```

---

## 🚨 Troubleshooting Guide

### Issue 1: CUDA Out of Memory

**Symptoms**:
```
RuntimeError: CUDA out of memory. Tried to allocate X GB
```

**Solution**:
```python
# In train_resnet50_cifar100.py, line 35:
BATCH_SIZE = 64  # Reduce from 128

# Or use gradient accumulation:
BATCH_SIZE = 32
ACCUMULATION_STEPS = 4  # Effective batch size = 128
```

### Issue 2: Slow Training (CPU Fallback)

**Symptoms**:
- Training takes >10 hours
- Logs show "Selected device: cpu"

**Solution**:
```bash
# Check CUDA availability
python test_cuda.py

# If CUDA not available, fix PyTorch installation:
pip uninstall torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Issue 3: Dataset Download Fails

**Symptoms**:
```
URLError: <urlopen error [Errno -3] Temporary failure in name resolution>
```

**Solution**:
```bash
# Check internet connection
ping google.com

# Or manually download CIFAR-100:
wget https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
tar -xzf cifar-100-python.tar.gz -C data/
```

### Issue 4: Low Accuracy (<70%)

**Check**:
1. Training completed all 50 epochs
2. Data augmentation enabled (check config)
3. Learning rate schedule working (check logs)
4. No NaN losses (check training history)

**Debug**:
```python
# Check model architecture
print(model)

# Verify data normalization
print(f"Mean: {train_dataset.transform.transforms[-1].mean}")
print(f"Std: {train_dataset.transform.transforms[-1].std}")
```

### Issue 5: Import Error

**Symptoms**:
```
ModuleNotFoundError: No module named 'torch'
```

**Solution**:
```bash
# Install dependencies
pip install torch torchvision

# Verify installation
python -c "import torch; print(torch.__version__)"
```

---

## 📊 Expected Performance Benchmarks

### Training Time (50 epochs)

| GPU | Batch Size | Time/Epoch | Total Time |
|-----|------------|------------|------------|
| V100 | 128 | 2-3 min | 2-2.5 hours |
| A100 | 128 | 1-1.5 min | 1-1.5 hours |
| RTX 3090 | 128 | 2.5-3.5 min | 2-3 hours |
| GTX 1080 | 64 | 5-7 min | 4-6 hours |

### Accuracy Progression

| Epoch | Expected Accuracy |
|-------|-------------------|
| 10 | 35-45% |
| 20 | 55-65% |
| 30 | 65-72% |
| 40 | 72-76% |
| 50 | 75-78% |

### Checkpoint Sizes

| File | Size | Description |
|------|------|-------------|
| best_model.pth | ~90 MB | Best validation accuracy |
| final_model.pth | ~90 MB | Final epoch |
| checkpoint_epoch_*.pth | ~90 MB each | Periodic saves |

---

## ✅ Success Checklist

Before considering training complete, verify:

- [ ] All 50 epochs completed
- [ ] Final test accuracy ≥ 70%
- [ ] `best_model.pth` exists in `checkpoints/`
- [ ] `training_history.txt` has 50 lines
- [ ] Model loads without errors
- [ ] Inference works correctly

---

## 🔄 Resuming Interrupted Training

If training is interrupted (power loss, manual stop, etc.):

```python
# In train_resnet50_cifar100.py, before training loop:

# Load latest checkpoint
checkpoint_files = sorted(Path(config.CHECKPOINT_DIR).glob('checkpoint_epoch_*.pth'))
if checkpoint_files:
    latest_checkpoint = checkpoint_files[-1]
    checkpoint = torch.load(latest_checkpoint)

    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    start_epoch = checkpoint['epoch'] + 1
    print(f"Resuming from epoch {start_epoch}")
else:
    start_epoch = 1

# Modify training loop:
for epoch in range(start_epoch, config.EPOCHS + 1):
    # ... training code ...
```

---

## 📝 Logging and Monitoring

### Training History Format

`logs/training_history.txt` contains CSV data:
```csv
epoch,train_loss,train_acc,test_loss,test_acc,lr
1,4.1234,5.67,3.9876,8.45,0.099500
2,3.8765,12.34,3.6543,15.67,0.098900
```

### Plotting Results

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load history
df = pd.read_csv('logs/training_history.txt')

# Plot accuracy
plt.figure(figsize=(10, 5))
plt.plot(df['epoch'], df['train_acc'], label='Train')
plt.plot(df['epoch'], df['test_acc'], label='Test')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.title('ResNet50 CIFAR-100 Training')
plt.savefig('training_curve.png')
```

---

## 🎯 Next Steps After Training

1. **Validate Model Quality**
   - Run inference on test set
   - Verify accuracy matches training logs
   - Check model size and parameter count

2. **Use for Research**
   - Pruning experiments (UPSCALE-Aware, LAMP, etc.)
   - Quantization studies
   - Knowledge distillation

3. **Share Results**
   - Document final accuracy
   - Save training curves
   - Archive best checkpoint

---

**Version**: 1.0.0
**Last Updated**: 2025-10-29
**Status**: Production Ready ✅
