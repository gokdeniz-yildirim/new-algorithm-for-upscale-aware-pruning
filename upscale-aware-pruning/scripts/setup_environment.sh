#!/bin/bash

# Setup script for UPSCALE-Aware Pruning environment

echo "🚀 Setting up UPSCALE-Aware Pruning environment..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
NC='\033[0m' # No Color

# Check Python version
PYTHON_VERSION=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "Python version: $PYTHON_VERSION"

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install core dependencies
echo "Installing core dependencies..."
pip install torch>=2.0.0 torchvision>=0.15.0 numpy>=1.24.0

# Try to install UPSCALE
echo "Installing UPSCALE..."
pip install apple-upscale>=0.1.1 || echo -e "${RED}Warning: UPSCALE installation may have failed${NC}"

# Install development dependencies
echo "Installing development dependencies..."
pip install pytest>=7.4.0 pytest-cov>=4.1.0 pytest-xdist>=3.3.0
pip install mypy>=1.5.0 flake8>=6.1.0 black>=23.9.0 isort>=5.12.0

# Install other dependencies
echo "Installing additional dependencies..."
pip install matplotlib>=3.7.0 tqdm>=4.66.0 tensorboard>=2.14.0

# Install project in development mode
echo "Installing project in development mode..."
pip install -e .

# Verify installations
echo ""
echo "📦 Verifying installations..."
python3 -c "import torch; print(f'✅ PyTorch {torch.__version__} installed')" || echo -e "${RED}❌ PyTorch not installed${NC}"
python3 -c "import torchvision; print(f'✅ TorchVision installed')" || echo -e "${RED}❌ TorchVision not installed${NC}"
python3 -c "import pytest; print(f'✅ pytest installed')" || echo -e "${RED}❌ pytest not installed${NC}"

# Try to import UPSCALE
python3 -c "import upscale; print(f'✅ UPSCALE installed')" 2>/dev/null || echo -e "${RED}⚠️  UPSCALE not found - manual installation may be needed${NC}"

echo ""
echo -e "${GREEN}✅ Environment setup complete!${NC}"
echo ""
echo "To activate the environment, run:"
echo "    source venv/bin/activate"