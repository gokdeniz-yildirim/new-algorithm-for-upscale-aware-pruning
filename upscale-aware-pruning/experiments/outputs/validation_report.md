# UPSCALE-Aware Pruning Validation Report

Generated: 2025-10-26T03:42:31.780705

## Critical Threshold: ρ ≥ 0.7

## Model Results

### ResNet18

- **Channels**: 64
- **Consumers**: 50
- **Best Temperature**: T=5.0
- **Best Correlation**: ρ=0.891
- **Pass Rate**: 72.7%

### MobileNetV2

- **Channels**: 32
- **Consumers**: 50
- **Best Temperature**: T=1.0
- **Best Correlation**: ρ=0.920
- **Pass Rate**: 72.7%

## Decision: **REFINE**

Proxy loss does not sufficiently approximate UPSCALE MRAP. Need to refine formulation.
