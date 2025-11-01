"""
Pytest configuration with device-aware fixtures.
This provides GPU-ready test infrastructure for all tests.
"""

import pytest
import torch
import gc
import os


@pytest.fixture(scope='session')
def cuda_available():
    """Check if CUDA is available."""
    return torch.cuda.is_available()


@pytest.fixture(params=['cpu', 'cuda'])
def device(request, cuda_available):
    """Parametrized fixture for device testing.

    This fixture will run tests on both CPU and GPU automatically.
    Tests using this fixture will be executed twice: once on CPU, once on GPU.
    If CUDA is not available, GPU tests will be skipped.
    """
    device_type = request.param
    if device_type == 'cuda' and not cuda_available:
        pytest.skip("CUDA not available")
    return torch.device(device_type)


@pytest.fixture
def cpu_device():
    """CPU device fixture for CPU-only tests."""
    return torch.device('cpu')


@pytest.fixture
def gpu_device(cuda_available):
    """GPU device fixture for GPU-only tests.

    Automatically skips test if CUDA is not available.
    """
    if not cuda_available:
        pytest.skip("CUDA not available")
    return torch.device('cuda')


@pytest.fixture(autouse=True)
def cleanup_gpu():
    """Automatically cleanup GPU memory after each test.

    This runs after every test to prevent GPU memory leaks.
    """
    yield
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        gc.collect()


@pytest.fixture
def default_device():
    """Default device based on availability (prefers GPU)."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# Helper functions for device management

def to_device(device, *args):
    """Helper to move multiple objects to device.

    Args:
        device: Target device
        *args: Objects to move (models, tensors, etc.)

    Returns:
        Single object or tuple of objects moved to device
    """
    results = []
    for obj in args:
        if hasattr(obj, 'to'):
            results.append(obj.to(device))
        else:
            results.append(obj)
    return results[0] if len(results) == 1 else results


def ensure_same_device(*tensors):
    """Ensure all tensors are on the same device.

    Args:
        *tensors: Tensors to check and move

    Returns:
        Tuple of tensors all on the same device (first tensor's device)
    """
    if not tensors:
        return tensors

    device = tensors[0].device
    results = []
    for t in tensors:
        if hasattr(t, 'to'):
            results.append(t.to(device))
        else:
            results.append(t)

    return tuple(results)


class DeviceContext:
    """Context manager for device operations.

    Example:
        with DeviceContext('cuda:0') as device:
            # All operations here use cuda:0
            tensor = torch.randn(10, device=device)
    """

    def __init__(self, device='auto'):
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

    def __enter__(self):
        if self.device.type == 'cuda' and torch.cuda.is_available():
            self.prev_device = torch.cuda.current_device()
            torch.cuda.set_device(self.device)
        return self.device

    def __exit__(self, *args):
        if self.device.type == 'cuda' and hasattr(self, 'prev_device'):
            torch.cuda.set_device(self.prev_device)


# Markers for test categorization

def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "gpu_required: mark test as requiring GPU"
    )
    config.addinivalue_line(
        "markers", "cpu_only: mark test as CPU only"
    )
    config.addinivalue_line(
        "markers", "memory_intensive: mark test as memory intensive"
    )


# Skip conditions

requires_gpu = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Test requires GPU"
)

cpu_only = pytest.mark.skipif(
    torch.cuda.is_available() and os.environ.get('FORCE_GPU_TESTS', '0') == '1',
    reason="Test is CPU only"
)


# Performance benchmarking fixtures

@pytest.fixture
def benchmark_timer():
    """Simple timer for performance benchmarking."""
    import time

    class Timer:
        def __init__(self):
            self.times = []

        def start(self):
            self.start_time = time.perf_counter()

        def stop(self):
            if hasattr(self, 'start_time'):
                elapsed = time.perf_counter() - self.start_time
                self.times.append(elapsed)
                del self.start_time
                return elapsed
            return None

        def mean(self):
            return sum(self.times) / len(self.times) if self.times else 0

        def total(self):
            return sum(self.times)

    return Timer()


@pytest.fixture
def memory_tracker(cuda_available):
    """Track GPU memory usage during tests."""

    class MemoryTracker:
        def __init__(self, use_cuda):
            self.use_cuda = use_cuda
            self.initial = None
            self.peak = None

        def start(self):
            if self.use_cuda:
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                self.initial = torch.cuda.memory_allocated()

        def stop(self):
            if self.use_cuda:
                torch.cuda.synchronize()
                self.peak = torch.cuda.max_memory_allocated()
                return self.peak - (self.initial or 0)
            return 0

        def get_peak_mb(self):
            if self.peak is not None:
                return self.peak / (1024 * 1024)
            return 0

    return MemoryTracker(cuda_available)


# Test data generators

@pytest.fixture
def create_test_model():
    """Factory fixture to create test models."""

    def _create_model(model_type='linear', device='cpu'):
        device = torch.device(device)

        if model_type == 'linear':
            model = torch.nn.Linear(10, 5)
        elif model_type == 'conv':
            model = torch.nn.Sequential(
                torch.nn.Conv2d(3, 16, 3),
                torch.nn.ReLU(),
                torch.nn.Conv2d(16, 32, 3)
            )
        elif model_type == 'resnet':
            import torchvision.models as models
            model = models.resnet18(pretrained=False)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        return model.to(device)

    return _create_model


@pytest.fixture
def create_test_data():
    """Factory fixture to create test data."""

    def _create_data(shape, device='cpu', dtype=torch.float32):
        device = torch.device(device)
        return torch.randn(shape, device=device, dtype=dtype)

    return _create_data

# Add missing fixtures for comprehensive testing
@pytest.fixture
def single_cifar100_image(device):
    """Single CIFAR100 image for testing."""
    return torch.randn(3, 32, 32).to(device)


@pytest.fixture
def batch_cifar100_images(device):
    """Batch of CIFAR100 images for testing."""
    return torch.randn(4, 3, 32, 32).to(device)


@pytest.fixture
def gamma_scores(device):
    """Sample gamma scores for testing."""
    return torch.rand(64).to(device).requires_grad_(True)


@pytest.fixture
def consumer_matrix(device):
    """Sample consumer matrix for testing."""
    return (torch.rand(10, 64) > 0.5).float().to(device)


@pytest.fixture
def sample_model(device):
    """Sample ResNet18 model for testing."""
    import torchvision.models as models
    model = models.resnet18(pretrained=False)
    return model.to(device)

# Additional missing fixtures
@pytest.fixture
def cifar100_dataset():
    """CIFAR100 dataset fixture."""
    import torchvision.datasets as datasets
    import torchvision.transforms as transforms
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    # Use a small subset for testing
    dataset = datasets.CIFAR100(
        root='/tmp/data', 
        train=False, 
        download=True,
        transform=transform
    )
    return dataset


@pytest.fixture
def sample_cifar100_batch(device):
    """Sample CIFAR100 batch."""
    batch_size = 4
    images = torch.randn(batch_size, 3, 32, 32).to(device)
    labels = torch.randint(0, 100, (batch_size,)).to(device)
    return images, labels


@pytest.fixture  
def real_model(device):
    """Real ResNet model for testing."""
    import torchvision.models as models
    model = models.resnet18(weights=None)
    return model.to(device)


@pytest.fixture
def create_test_model(device):
    """Factory for creating test models."""
    def _create(name='resnet18'):
        import torchvision.models as models
        if name == 'resnet18':
            model = models.resnet18(weights=None)
        elif name == 'mobilenet':
            model = models.mobilenet_v2(weights=None)
        else:
            model = models.resnet18(weights=None)
        return model.to(device)
    return _create


@pytest.fixture
def create_test_data(device):
    """Factory for creating test data."""
    def _create(batch_size=4, channels=3, height=224, width=224):
        data = torch.randn(batch_size, channels, height, width).to(device)
        return data
    return _create
