# UPSCALE-Aware Pruning Development Guide

## Step-by-Step Development Workflow with TDD and Real Data

---

## Table of Contents

1. [Development Environment Setup](#1-development-environment-setup)
2. [TDD Workflow Examples](#2-tdd-workflow-examples)
3. [Real Data Usage Examples](#3-real-data-usage-examples)
4. [Integration Testing](#4-integration-testing)
5. [Performance Profiling](#5-performance-profiling)
6. [Debugging Strategies](#6-debugging-strategies)

---

## 1. Development Environment Setup

### 1.1 Project Structure

```bash
upscale-aware-pruning/
├── src/
│   └── upscale_aware/
│       ├── __init__.py
│       ├── proxy_loss.py       # Differentiable MRAP approximation
│       ├── saliency.py          # Structure-aware importance
│       ├── scalable_layers.py   # Layers with learnable gamma
│       ├── trainer.py           # Training pipeline
│       └── utils.py             # Helper functions
├── tests/
│   ├── conftest.py              # Pytest configuration
│   ├── test_proxy_loss.py       # Proxy loss tests
│   ├── test_saliency.py         # Saliency tests
│   ├── test_scalable_layers.py  # Layer tests
│   ├── test_trainer.py          # Training tests
│   ├── test_utils.py            # Utility tests
│   └── test_integration.py      # End-to-end tests
├── experiments/
│   ├── run_poc.py               # Proof of concept
│   ├── run_correlation.py       # MRAP correlation analysis
│   ├── run_comparison.py        # Baseline comparisons
│   └── run_baseline.py          # UPSCALE baseline
├── requirements.txt
├── setup.py
└── README.md
```

### 1.2 Dependencies Installation

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Install UPSCALE
pip install apple-upscale

# Install project in development mode
pip install -e .
```

### 1.3 Requirements File

```txt
# requirements.txt
torch>=2.0.0
torchvision>=0.15.0
apple-upscale>=0.1.1
numpy>=1.24.0
pytest>=7.4.0
pytest-cov>=4.1.0
mypy>=1.5.0
flake8>=6.1.0
black>=23.9.0
memory-profiler>=0.61.0
matplotlib>=3.7.0
tqdm>=4.66.0
```

---

## 2. TDD Workflow Examples

### 2.1 Example: Implementing Proxy Loss Module

#### Step 1: Write Failing Test (RED)

```python
# tests/test_proxy_loss.py
import pytest
import torch
import torchvision.models as models
from upscale_aware.proxy_loss import ProxyLossModule

class TestProxyLossModule:
    @pytest.fixture
    def real_model(self):
        """Load real ResNet-18 model."""
        return models.resnet18(pretrained=True).eval()

    @pytest.fixture
    def real_input(self):
        """Create real CIFAR-10 sized input."""
        # Using real data shape but synthetic values for speed
        # In production, load from actual CIFAR-10
        return torch.randn(1, 3, 32, 32)

    @pytest.fixture
    def connection_matrix(self, real_model, real_input):
        """Extract real consumer connections from UPSCALE."""
        from upscale import PruningManager

        # Get real trace from UPSCALE
        pm = PruningManager(real_model)
        pm.compute([real_input])

        # Extract consumer connections (simplified)
        # In reality, parse pm._consumers
        n_consumers = 10  # Example
        n_channels = 64   # First conv output channels

        # This should be extracted from real trace
        A = torch.zeros(n_consumers, n_channels)
        # ... extraction logic ...
        return A

    def test_proxy_loss_forward(self, connection_matrix):
        """Test proxy loss forward pass with real connections."""
        n_channels = connection_matrix.shape[1]
        gamma = torch.rand(n_channels, requires_grad=True)

        # This will fail initially (module doesn't exist)
        loss_module = ProxyLossModule(temperature=1.0)
        loss = loss_module(gamma, connection_matrix)

        # Assertions
        assert isinstance(loss, torch.Tensor)
        assert loss.requires_grad
        assert loss.item() < 0  # Should be negative (we minimize negative MRAP)

    def test_proxy_loss_gradient(self, connection_matrix):
        """Test gradient flow through proxy loss."""
        n_channels = connection_matrix.shape[1]
        gamma = torch.rand(n_channels, requires_grad=True)

        loss_module = ProxyLossModule(temperature=1.0)
        loss = loss_module(gamma, connection_matrix)
        loss.backward()

        assert gamma.grad is not None
        assert not torch.isnan(gamma.grad).any()
        assert not torch.isinf(gamma.grad).any()

    def test_proxy_loss_convergence(self, connection_matrix):
        """Test that proxy loss approximates discrete MRAP when gamma is binary."""
        n_channels = connection_matrix.shape[1]

        # Binary gamma
        gamma_binary = torch.randint(0, 2, (n_channels,)).float()

        # Test with decreasing temperature
        loss_module_high_T = ProxyLossModule(temperature=1.0)
        loss_module_low_T = ProxyLossModule(temperature=0.01)

        loss_high = loss_module_high_T(gamma_binary, connection_matrix)
        loss_low = loss_module_low_T(gamma_binary, connection_matrix)

        # Lower temperature should give sharper approximation
        assert abs(loss_low.item()) >= abs(loss_high.item())
```

#### Step 2: Write Minimal Implementation (GREEN)

```python
# src/upscale_aware/proxy_loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class ProxyLossModule(nn.Module):
    """Differentiable proxy loss for MRAP optimization.

    This module implements a soft approximation of UPSCALE's MRAP objective
    using LogSumExp relaxation to enable gradient-based optimization.

    Args:
        temperature: Temperature parameter for LogSumExp relaxation.
        iterations: Number of DP iterations for path finding.
    """

    def __init__(self, temperature: float = 1.0, iterations: int = 10):
        super().__init__()
        self.temperature = temperature
        self.iterations = iterations

    def forward(
        self,
        gamma: torch.Tensor,
        connection_matrix: torch.Tensor
    ) -> torch.Tensor:
        """Compute proxy loss.

        Args:
            gamma: Channel importance scores, shape (C,)
            connection_matrix: Consumer connections, shape (N, C)
                where N = number of consumers, C = number of channels

        Returns:
            Scalar loss value (negative soft MRAP)
        """
        n_consumers, n_channels = connection_matrix.shape

        # Compute soft node costs: R_n[i] = sum_j gamma_j * A[i,j]
        node_costs = torch.matmul(connection_matrix, gamma)  # (N,)

        # Compute soft edge costs: R_e[i,j] = -sum_k gamma_k * A[i,k] * A[j,k]
        # This is equivalent to -A @ diag(gamma) @ A^T
        A_weighted = connection_matrix * gamma.unsqueeze(0)  # (N, C)
        edge_costs = -torch.matmul(A_weighted, connection_matrix.t())  # (N, N)

        # Initialize DP values
        dp_values = node_costs.clone()  # (N,)

        # Iterative DP with LogSumExp relaxation
        for _ in range(self.iterations):
            new_dp = torch.zeros_like(dp_values)

            for i in range(n_consumers):
                # Collect incoming values
                incoming = []
                for j in range(n_consumers):
                    if i != j and edge_costs[j, i] > -float('inf'):
                        value = dp_values[j] + edge_costs[j, i] + node_costs[i]
                        incoming.append(value)

                if incoming:
                    # LogSumExp aggregation
                    incoming_tensor = torch.stack(incoming)
                    new_dp[i] = self.temperature * torch.logsumexp(
                        incoming_tensor / self.temperature, dim=0
                    )
                else:
                    new_dp[i] = node_costs[i]

            dp_values = new_dp

        # Final aggregation: soft maximum over all starting nodes
        soft_mrap = self.temperature * torch.logsumexp(
            dp_values / self.temperature, dim=0
        )

        # Return negative (we minimize loss, but want to maximize MRAP)
        return -soft_mrap


def compute_proxy_loss(
    gamma: torch.Tensor,
    connection_matrix: torch.Tensor,
    temperature: float = 1.0,
    iterations: int = 10
) -> torch.Tensor:
    """Functional interface for proxy loss computation.

    Args:
        gamma: Channel importance scores
        connection_matrix: Consumer connection matrix
        temperature: LogSumExp temperature
        iterations: Number of DP iterations

    Returns:
        Proxy loss value
    """
    module = ProxyLossModule(temperature, iterations)
    return module(gamma, connection_matrix)
```

#### Step 3: Refactor and Optimize (REFACTOR)

```python
# Optimized version with sparse operations and caching
class ProxyLossModule(nn.Module):
    def __init__(self, temperature: float = 1.0, iterations: int = 10):
        super().__init__()
        self.temperature = temperature
        self.iterations = iterations
        self._cache = {}

    def _compute_edge_costs_sparse(
        self,
        gamma: torch.Tensor,
        connection_matrix: torch.Tensor
    ) -> torch.Tensor:
        """Compute edge costs using sparse operations when beneficial."""
        sparsity = (connection_matrix == 0).float().mean()

        if sparsity > 0.7:  # Use sparse operations if matrix is >70% sparse
            # Convert to sparse and compute
            A_sparse = connection_matrix.to_sparse()
            # ... sparse implementation ...
        else:
            # Dense computation
            A_weighted = connection_matrix * gamma.unsqueeze(0)
            return -torch.matmul(A_weighted, connection_matrix.t())

    # ... rest of optimized implementation ...
```

### 2.2 Example: Implementing Structure-Aware Saliency

#### Step 1: Write Test First

```python
# tests/test_saliency.py
import pytest
import torch
import torchvision.models as models
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
from upscale_aware.saliency import StructureAwareSaliency

class TestStructureAwareSaliency:
    @pytest.fixture
    def real_setup(self):
        """Setup with real model and data."""
        # Load real model
        model = models.resnet18(pretrained=True)
        model.eval()

        # Load real dataset (subset for testing)
        dataset = CIFAR10(
            root='./data',
            train=False,
            download=True,
            transform=transforms.ToTensor()
        )
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False)

        # Get one real sample
        real_input, real_label = next(iter(dataloader))

        return model, real_input, real_label

    def test_saliency_computation(self, real_setup):
        """Test saliency computation with real model and data."""
        model, real_input, real_label = real_setup

        # Initialize saliency module
        saliency = StructureAwareSaliency(
            model=model,
            sample_input=real_input,
            weights=(1.0, 0.5, 0.2, 0.1, 0.2)
        )

        # Compute saliency scores
        scores = saliency.compute()

        # Assertions
        assert isinstance(scores, torch.Tensor)
        assert scores.shape[0] == 64  # ResNet18 first conv has 64 channels
        assert torch.all(scores >= 0)
        assert torch.all(scores <= 1)  # Assuming normalization

    def test_saliency_components(self, real_setup):
        """Test individual saliency components."""
        model, real_input, real_label = real_setup

        saliency = StructureAwareSaliency(model, real_input)

        # Test task saliency
        task_scores = saliency._compute_task_saliency()
        assert task_scores.shape[0] > 0

        # Test structural benefit
        struct_scores = saliency._compute_structural_benefit()
        assert struct_scores.shape == task_scores.shape

        # Test degree centrality
        degree_scores = saliency._compute_degree_centrality()
        assert degree_scores.shape == task_scores.shape
```

#### Step 2: Implement to Pass Tests

```python
# src/upscale_aware/saliency.py
import torch
import torch.nn as nn
from typing import Tuple, Optional
from upscale import PruningManager
from .proxy_loss import ProxyLossModule
from .utils import extract_consumer_connections

class StructureAwareSaliency(nn.Module):
    """Structure-aware saliency computation for UPSCALE-aware pruning.

    Combines multiple metrics:
    1. Task importance (gradient-based)
    2. Structural benefit (MRAP impact)
    3. Degree centrality (usage frequency)
    4. Sharing quality (connection patterns)
    """

    def __init__(
        self,
        model: nn.Module,
        sample_input: torch.Tensor,
        weights: Tuple[float, float, float, float, float] = (1.0, 0.5, 0.2, 0.1, 0.2),
        temperature: float = 1.0
    ):
        super().__init__()
        self.model = model
        self.sample_input = sample_input
        self.weights = weights
        self.temperature = temperature

        # Extract consumer connections using UPSCALE
        self.connection_matrix = extract_consumer_connections(model, sample_input)
        self.n_consumers, self.n_channels = self.connection_matrix.shape

        # Initialize learnable gamma parameters
        self.gamma = nn.Parameter(torch.ones(self.n_channels))

        # Initialize proxy loss module
        self.proxy_loss = ProxyLossModule(temperature=temperature)

    def _compute_task_saliency(self) -> torch.Tensor:
        """Compute gradient-based task importance."""
        # Forward pass with current gamma
        # This requires integrating gamma into the model
        # For now, simplified version

        output = self.model(self.sample_input)
        # Compute task loss (simplified - should use real labels)
        task_loss = output.mean()  # Placeholder

        # Compute gradients w.r.t gamma
        grads = torch.autograd.grad(
            task_loss, self.gamma, retain_graph=True
        )[0]

        return torch.abs(grads)

    def _compute_structural_benefit(self) -> torch.Tensor:
        """Compute structural benefit scores."""
        benefits = torch.zeros(self.n_channels)

        # First-order approximation: B(j) ≈ gamma_j * ∂MRAP/∂gamma_j
        proxy_loss_val = self.proxy_loss(self.gamma, self.connection_matrix)

        grads = torch.autograd.grad(
            proxy_loss_val, self.gamma, retain_graph=True
        )[0]

        benefits = self.gamma * (-grads)  # Negative because loss is -MRAP

        return benefits

    def _compute_degree_centrality(self) -> torch.Tensor:
        """Compute degree centrality for each channel."""
        # Sum over consumers
        degrees = self.connection_matrix.sum(dim=0)

        # Normalize
        max_degree = degrees.max()
        if max_degree > 0:
            degrees = degrees / max_degree

        return degrees

    def _compute_sharing_quality(self) -> torch.Tensor:
        """Compute sharing quality scores."""
        quality_scores = torch.zeros(self.n_channels)

        for j in range(self.n_channels):
            # Find consumers using channel j
            users = torch.where(self.connection_matrix[:, j] > 0)[0]

            if len(users) <= 1:
                quality_scores[j] = 0.0
                continue

            # Compute overlap between users
            total_overlap = 0
            count = 0

            for i in range(len(users)):
                for k in range(i + 1, len(users)):
                    overlap = (
                        self.connection_matrix[users[i]] *
                        self.connection_matrix[users[k]]
                    ).sum()
                    total_overlap += overlap
                    count += 1

            if count > 0:
                quality_scores[j] = total_overlap / count / len(users)

        # Normalize
        max_quality = quality_scores.max()
        if max_quality > 0:
            quality_scores = quality_scores / max_quality

        return quality_scores

    def compute(self) -> torch.Tensor:
        """Compute combined saliency scores.

        Returns:
            Saliency scores for each channel, shape (C,)
        """
        # Compute components
        task_scores = self._compute_task_saliency()
        struct_scores = self._compute_structural_benefit()
        degree_scores = self._compute_degree_centrality()
        share_scores = self._compute_sharing_quality()

        # Combine with weights
        w_task, w_struct, w_degree, w_between, w_share = self.weights

        combined = (
            w_task * task_scores +
            w_struct * (-struct_scores) +  # Negative because we want to keep beneficial channels
            w_degree * degree_scores +
            w_share * share_scores
        )

        # Normalize to [0, 1]
        min_val = combined.min()
        max_val = combined.max()
        if max_val > min_val:
            combined = (combined - min_val) / (max_val - min_val)

        return combined
```

---

## 3. Real Data Usage Examples

### 3.1 Loading Real Models and Data

```python
# experiments/data_loader.py
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset

def get_real_model(model_name: str = 'resnet18', pretrained: bool = True):
    """Load a real pretrained model.

    Args:
        model_name: Model architecture name
        pretrained: Whether to load pretrained weights

    Returns:
        PyTorch model
    """
    model_fn = getattr(torchvision.models, model_name)
    model = model_fn(pretrained=pretrained)
    return model

def get_real_dataset(dataset_name: str = 'cifar10', subset_size: Optional[int] = None):
    """Load a real dataset.

    Args:
        dataset_name: Dataset name (cifar10, cifar100, imagenet)
        subset_size: If specified, use only this many samples

    Returns:
        Dataset and dataloader
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    if dataset_name == 'cifar10':
        dataset = torchvision.datasets.CIFAR10(
            root='./data',
            train=True,
            download=True,
            transform=transform
        )
    elif dataset_name == 'cifar100':
        dataset = torchvision.datasets.CIFAR100(
            root='./data',
            train=True,
            download=True,
            transform=transform
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    if subset_size:
        indices = list(range(min(subset_size, len(dataset))))
        dataset = Subset(dataset, indices)

    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4
    )

    return dataset, dataloader

def extract_real_consumer_connections(model, sample_input):
    """Extract real consumer connections from UPSCALE trace.

    Args:
        model: PyTorch model
        sample_input: Sample input tensor

    Returns:
        Consumer connection matrix A
    """
    from upscale import PruningManager

    # Initialize pruning manager
    pm = PruningManager(model)

    # Compute trace with real forward pass
    pm.compute([sample_input])

    # Access internal consumers (this is simplified)
    # In practice, need to properly parse pm._consumers
    consumers = pm._consumers

    # Build connection matrix
    # This requires understanding UPSCALE's internal structure
    # ... implementation details ...

    return connection_matrix
```

### 3.2 Integration Test with Real Data

```python
# tests/test_integration.py
import pytest
import torch
from experiments.data_loader import get_real_model, get_real_dataset
from upscale_aware.trainer import UPSCALEAwareTrainer

class TestIntegration:
    def test_end_to_end_training(self):
        """Test full training pipeline with real data."""
        # Load real model and data
        model = get_real_model('resnet18', pretrained=True)
        dataset, dataloader = get_real_dataset('cifar10', subset_size=100)

        # Initialize trainer
        trainer = UPSCALEAwareTrainer(
            model=model,
            dataloader=dataloader,
            proxy_weight=0.001,
            sparsity_weight=0.0001
        )

        # Train for one epoch
        initial_accuracy = trainer.evaluate()
        trainer.train_epoch()
        final_accuracy = trainer.evaluate()

        # Check that training occurred
        assert final_accuracy >= initial_accuracy - 0.1  # Allow small drop

        # Check that gamma evolved
        gamma_values = trainer.get_gamma_values()
        assert not torch.all(gamma_values == 1.0)  # Should have changed

        # Export pruned model
        pruned_model = trainer.export_pruned_model()
        assert pruned_model is not None

    def test_upscale_compatibility(self):
        """Test that our system works with UPSCALE API."""
        from upscale import MaskingManager
        from upscale_aware.saliency import StructureAwareSaliency

        model = get_real_model('resnet18')
        sample_input = torch.randn(1, 3, 224, 224)

        # Our saliency should work as UPSCALE heuristic
        saliency = StructureAwareSaliency(model, sample_input)

        # This should work without errors
        mm = MaskingManager(model)
        mm.importance(saliency).mask(amount=0.5)

        assert True  # If we got here, compatibility test passed
```

---

## 4. Integration Testing

### 4.1 Testing Checklist

```python
# tests/conftest.py
import pytest
import torch

@pytest.fixture(scope='session')
def real_models():
    """Provide real models for testing."""
    return {
        'resnet18': torchvision.models.resnet18(pretrained=True),
        'resnet50': torchvision.models.resnet50(pretrained=True),
        'mobilenet': torchvision.models.mobilenet_v2(pretrained=True)
    }

@pytest.fixture(scope='session')
def real_datasets():
    """Provide real datasets for testing."""
    return {
        'cifar10': get_real_dataset('cifar10', subset_size=100),
        'cifar100': get_real_dataset('cifar100', subset_size=100)
    }

def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "real_data: marks tests that use real data"
    )
```

### 4.2 Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=upscale_aware --cov-report=html

# Run only fast tests
pytest -m "not slow"

# Run only integration tests
pytest -m integration

# Run with real data
pytest -m real_data

# Run specific test file
pytest tests/test_proxy_loss.py

# Run with verbose output
pytest -v

# Run with parallel execution
pytest -n 4
```

---

## 5. Performance Profiling

### 5.1 Time Profiling

```python
# experiments/profile_performance.py
import cProfile
import pstats
from io import StringIO

def profile_proxy_loss():
    """Profile proxy loss computation."""
    model = get_real_model('resnet18')
    sample_input = torch.randn(1, 3, 224, 224)

    # Setup
    connection_matrix = extract_real_consumer_connections(model, sample_input)
    gamma = torch.rand(connection_matrix.shape[1])
    loss_module = ProxyLossModule()

    # Profile
    profiler = cProfile.Profile()
    profiler.enable()

    for _ in range(100):
        loss = loss_module(gamma, connection_matrix)

    profiler.disable()

    # Print results
    s = StringIO()
    ps = pstats.Stats(profiler, stream=s).sort_stats('cumulative')
    ps.print_stats(10)
    print(s.getvalue())
```

### 5.2 Memory Profiling

```python
from memory_profiler import profile

@profile
def memory_intensive_function():
    """Profile memory usage."""
    model = get_real_model('resnet50')  # Larger model
    connection_matrix = torch.rand(100, 2048)  # Large matrix

    # Operations that use memory
    gamma = torch.rand(2048)
    loss_module = ProxyLossModule()
    loss = loss_module(gamma, connection_matrix)

    return loss
```

---

## 6. Debugging Strategies

### 6.1 Common Issues and Solutions

```python
# debug_utils.py
import torch
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def check_gradient_flow(model):
    """Check if gradients are flowing properly."""
    for name, param in model.named_parameters():
        if param.grad is None:
            logger.warning(f"No gradient for {name}")
        elif torch.isnan(param.grad).any():
            logger.error(f"NaN gradient in {name}")
        elif torch.isinf(param.grad).any():
            logger.error(f"Inf gradient in {name}")
        else:
            grad_norm = param.grad.norm().item()
            logger.debug(f"Gradient norm for {name}: {grad_norm:.6f}")

def validate_connection_matrix(A):
    """Validate consumer connection matrix."""
    assert A.dtype == torch.float32, "Wrong dtype"
    assert torch.all(A >= 0), "Negative values in connection matrix"
    assert torch.all(A <= 1), "Values > 1 in connection matrix"

    sparsity = (A == 0).float().mean()
    logger.info(f"Connection matrix sparsity: {sparsity:.2%}")

    if sparsity > 0.9:
        logger.warning("Very sparse connection matrix - check extraction")

def debug_proxy_loss(gamma, A, temperature):
    """Debug proxy loss computation."""
    logger.info(f"Gamma range: [{gamma.min():.3f}, {gamma.max():.3f}]")
    logger.info(f"Connection shape: {A.shape}")
    logger.info(f"Temperature: {temperature}")

    # Compute components
    node_costs = torch.matmul(A, gamma)
    logger.info(f"Node costs range: [{node_costs.min():.3f}, {node_costs.max():.3f}]")

    # Check for numerical issues
    if temperature < 0.01:
        logger.warning("Very low temperature - may cause numerical instability")
```

### 6.2 Assertion-Based Development

```python
def compute_with_assertions(gamma, A):
    """Compute with runtime assertions."""
    # Input validation
    assert gamma.ndim == 1, f"Expected 1D gamma, got {gamma.ndim}D"
    assert A.ndim == 2, f"Expected 2D matrix, got {A.ndim}D"
    assert gamma.shape[0] == A.shape[1], "Dimension mismatch"

    # Computation
    result = some_computation(gamma, A)

    # Output validation
    assert not torch.isnan(result).any(), "NaN in result"
    assert not torch.isinf(result).any(), "Inf in result"

    return result
```

---

## Development Workflow Summary

1. **Always start with a test** (TDD)
2. **Use real data** from actual models and datasets
3. **Profile performance** before optimizing
4. **Validate at every step** with assertions
5. **Document complexity** in docstrings
6. **Maintain high coverage** (≥95%)
7. **Follow UPSCALE's workflow** exactly
8. **Include fine-tuning** after pruning

Remember: "Make it work, make it right, make it fast" - in that order!