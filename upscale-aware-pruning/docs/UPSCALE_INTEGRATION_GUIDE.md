# UPSCALE Integration Guide

## How to Integrate UPSCALE-Aware Pruning with Apple's UPSCALE Framework

---

## Table of Contents

1. [API Compatibility](#1-api-compatibility)
2. [Consumer Connection Extraction](#2-consumer-connection-extraction)
3. [Minimal Invasive Approach](#3-minimal-invasive-approach)
4. [Backward Compatibility](#4-backward-compatibility)
5. [Integration Examples](#5-integration-examples)
6. [Troubleshooting](#6-troubleshooting)

---

## 1. API Compatibility

### 1.1 UPSCALE's Expected Interface

UPSCALE expects heuristics to follow this interface:

```python
class Importance(nn.Module):
    """Base class for importance heuristics."""

    needs_feature_map_statistics = False
    name = 'base'

    def register(self, model):
        """Register hooks if needed (for HRank)."""
        return False

    def deregister(self, model):
        """Clean up hooks."""
        pass

    def forward(self, x):
        """Compute importance scores.

        Args:
            x: Tensor of shape (C, ...) representing channels

        Returns:
            Importance scores of shape (C,)
        """
        raise NotImplementedError()
```

### 1.2 Our Compatible Implementation

```python
# src/upscale_aware/integration.py
from upscale.masking.importance import Importance
import torch
import torch.nn as nn
from typing import Optional

class UPSCALEAwareSaliency(Importance):
    """UPSCALE-compatible wrapper for our structure-aware saliency.

    This class bridges our saliency computation with UPSCALE's API.
    """

    name = 'upscale_aware'
    needs_feature_map_statistics = False

    def __init__(
        self,
        model: Optional[nn.Module] = None,
        sample_input: Optional[torch.Tensor] = None,
        temperature: float = 1.0,
        weights: tuple = (1.0, 0.5, 0.2, 0.1, 0.2)
    ):
        super().__init__()
        self.model = model
        self.sample_input = sample_input
        self.temperature = temperature
        self.weights = weights
        self._saliency_scores = None
        self._connection_matrix = None

    def register(self, model: nn.Module) -> bool:
        """Register to collect consumer connections.

        Args:
            model: PyTorch model

        Returns:
            True if registration needed, False otherwise
        """
        if self.model is None:
            self.model = model

        # We need one forward pass to extract connections
        if self._connection_matrix is None:
            return True
        return False

    def deregister(self, model: nn.Module):
        """Compute saliency after collecting connections."""
        if self._connection_matrix is None:
            # Extract connections now that we have the trace
            self._extract_connections()

        # Compute saliency scores
        self._compute_saliency()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return precomputed saliency scores.

        Args:
            x: Channel tensor (unused, for API compatibility)

        Returns:
            Saliency scores of shape (C,)
        """
        if self._saliency_scores is None:
            # Fallback to magnitude if not computed
            return torch.norm(x, dim=1, p='fro')

        # Return our structure-aware scores
        return self._saliency_scores

    def _extract_connections(self):
        """Extract consumer connections from UPSCALE trace."""
        from upscale import PruningManager

        if self.sample_input is None:
            # Create sample input based on model
            self.sample_input = self._create_sample_input()

        # Use UPSCALE to trace connections
        pm = PruningManager(self.model)
        pm.compute([self.sample_input])

        # Extract connection matrix
        self._connection_matrix = self._parse_consumers(pm)

    def _parse_consumers(self, pm: PruningManager) -> torch.Tensor:
        """Parse consumer information from PruningManager.

        Args:
            pm: UPSCALE PruningManager after compute()

        Returns:
            Connection matrix A of shape (n_consumers, n_channels)
        """
        # Access internal consumers (implementation depends on UPSCALE version)
        # This is simplified - actual implementation needs careful parsing

        segments = pm.segments
        consumers_data = []

        for segment in segments:
            for consumer in segment.consumers:
                # Extract which channels this consumer uses
                channel_usage = self._extract_channel_usage(consumer)
                consumers_data.append(channel_usage)

        # Stack into matrix
        if consumers_data:
            A = torch.stack(consumers_data)
        else:
            # Fallback if extraction fails
            A = torch.ones(10, 64)  # Dummy shape

        return A

    def _compute_saliency(self):
        """Compute structure-aware saliency scores."""
        from .saliency import compute_saliency

        # Compute our advanced saliency
        self._saliency_scores = compute_saliency(
            model=self.model,
            connection_matrix=self._connection_matrix,
            sample_input=self.sample_input,
            temperature=self.temperature,
            weights=self.weights
        )

    def _create_sample_input(self) -> torch.Tensor:
        """Create sample input based on model architecture."""
        # Detect input size from first layer
        first_layer = next(self.model.children())

        if hasattr(first_layer, 'in_channels'):
            in_channels = first_layer.in_channels
        else:
            in_channels = 3  # Default for image models

        # Common input sizes
        if 'resnet' in self.model.__class__.__name__.lower():
            return torch.randn(1, in_channels, 224, 224)
        elif 'mobilenet' in self.model.__class__.__name__.lower():
            return torch.randn(1, in_channels, 224, 224)
        else:
            # Default size
            return torch.randn(1, in_channels, 32, 32)
```

---

## 2. Consumer Connection Extraction

### 2.1 Understanding UPSCALE's Trace

UPSCALE tracks channel usage through its trace mechanism:

```python
# Understanding trace structure
from upscale.pruning.trace import Consumer, Trace

# Trace is a list of sets
# Each set contains (tensor_id, channel_id) tuples
trace_example = [
    {(0, 0), (0, 1)},  # Output channel 0 uses input channels 0 and 1
    {(0, 2)},          # Output channel 1 uses input channel 2
    {(0, 1), (0, 3)}   # Output channel 2 uses input channels 1 and 3
]
```

### 2.2 Extraction Implementation

```python
# src/upscale_aware/utils.py
import torch
from typing import List, Dict, Tuple
from upscale.pruning.trace import Consumer

def extract_consumer_connections(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    target_layer: Optional[str] = None
) -> torch.Tensor:
    """Extract consumer connection matrix from UPSCALE trace.

    Args:
        model: PyTorch model
        sample_input: Sample input tensor
        target_layer: Specific layer to analyze (optional)

    Returns:
        Connection matrix A of shape (n_consumers, n_channels)
    """
    from upscale import PruningManager

    # Initialize and compute trace
    pm = PruningManager(model)
    pm.compute([sample_input])

    # Access segments (each segment is a group of related layers)
    segments = pm.segments

    if target_layer:
        # Find specific segment containing target layer
        target_segment = _find_segment_for_layer(segments, target_layer)
        if target_segment:
            segments = [target_segment]

    # Build connection matrix
    all_consumers = []
    max_channels = 0

    for segment in segments:
        # Each segment has producers and consumers
        for consumer_data in segment.consumers:
            # Extract channel usage for this consumer
            channel_usage = _parse_consumer_channels(consumer_data)
            all_consumers.append(channel_usage)
            max_channels = max(max_channels, max(channel_usage) + 1 if channel_usage else 0)

    # Create binary matrix
    n_consumers = len(all_consumers)
    A = torch.zeros(n_consumers, max_channels)

    for i, channels in enumerate(all_consumers):
        for ch in channels:
            if ch < max_channels:
                A[i, ch] = 1.0

    return A

def _parse_consumer_channels(consumer: Consumer) -> List[int]:
    """Parse which channels a consumer uses.

    Args:
        consumer: UPSCALE Consumer object

    Returns:
        List of channel indices
    """
    channels = set()

    # Consumer has a trace attribute
    if hasattr(consumer, 'trace'):
        for channel_trace in consumer.trace:
            # Each channel_trace is a set of (tensor_id, channel_id)
            for source in channel_trace:
                if isinstance(source, tuple) and len(source) == 2:
                    _, channel_id = source
                    channels.add(channel_id)

    return sorted(list(channels))

def _find_segment_for_layer(segments: List, layer_name: str):
    """Find segment containing specific layer.

    Args:
        segments: List of UPSCALE segments
        layer_name: Name of target layer

    Returns:
        Segment containing the layer, or None
    """
    for segment in segments:
        for layer in segment.layers:
            if hasattr(layer, '__name__') and layer_name in layer.__name__:
                return segment
    return None
```

### 2.3 Handling Multi-Producer Cases

```python
def handle_multi_producer_connections(
    consumers: List[Consumer]
) -> Tuple[torch.Tensor, Dict]:
    """Handle cases where channels have multiple producers.

    UPSCALE uses equivalence classes to reduce multi-producer
    to single-producer cases.

    Args:
        consumers: List of Consumer objects

    Returns:
        Reduced connection matrix and equivalence mapping
    """
    from upscale.pruning.reorder import get_equivalent_sources

    # Get equivalence classes
    equivalence = get_equivalent_sources(consumers)

    if equivalence is None:
        # Cannot reduce - use original
        return extract_basic_connections(consumers), {}

    new_to_olds, old_to_new = equivalence

    # Build reduced connection matrix
    reduced_consumers = []
    for consumer in consumers:
        # Remap sources using equivalence
        reduced_trace = _remap_trace(consumer.trace, old_to_new)
        reduced_consumers.append(reduced_trace)

    # Convert to matrix
    A = _traces_to_matrix(reduced_consumers)

    return A, old_to_new

def _remap_trace(trace, mapping):
    """Remap trace using equivalence classes."""
    remapped = []
    for channel_sources in trace:
        new_sources = set()
        for source in channel_sources:
            new_source = mapping.get(source, source)
            new_sources.add(new_source)
        remapped.append(new_sources)
    return remapped
```

---

## 3. Minimal Invasive Approach

### 3.1 Extension Points

We extend UPSCALE at specific points without modifying core files:

```python
# src/upscale_aware/extensions.py
"""Extensions to UPSCALE without modifying original code."""

from upscale.masking.mask import MaskingManager
from upscale.pruning.manager import PruningManager

class ExtendedMaskingManager:
    """Extended MaskingManager with our saliency support.

    This wraps the original MaskingManager and adds our functionality.
    """

    def __init__(self, model):
        self._original = MaskingManager(model)
        self.model = model

    def importance(self, heuristic=None):
        """Set importance heuristic.

        If heuristic is our UPSCALEAwareSaliency, perform
        additional setup.
        """
        if isinstance(heuristic, UPSCALEAwareSaliency):
            # Inject model and prepare connections
            heuristic.model = self.model
            heuristic._prepare_connections()

        # Call original
        return self._original.importance(heuristic)

    def mask(self, amount=0.5):
        """Apply masking with amount."""
        return self._original.mask(amount)

    # Proxy all other methods
    def __getattr__(self, name):
        return getattr(self._original, name)
```

### 3.2 Adding to UPSCALE's Heuristic Registry

```python
# src/upscale_aware/register.py
"""Register our heuristic with UPSCALE."""

def register_upscale_aware():
    """Register UPSCALEAwareSaliency as available heuristic.

    This allows users to use it by name:
    MaskingManager(model).importance('upscale_aware').mask()
    """
    from upscale.masking import importance

    # Add to UPSCALE's heuristic registry (if it exists)
    if hasattr(importance, '_HEURISTICS'):
        importance._HEURISTICS['upscale_aware'] = UPSCALEAwareSaliency
    else:
        # Monkey-patch if no registry
        importance.UPSCALEAware = UPSCALEAwareSaliency

# Auto-register on import
register_upscale_aware()
```

---

## 4. Backward Compatibility

### 4.1 Compatibility Layer

Ensure our system works with different UPSCALE versions:

```python
# src/upscale_aware/compat.py
"""Compatibility layer for different UPSCALE versions."""

import pkg_resources

def get_upscale_version():
    """Get installed UPSCALE version."""
    try:
        version = pkg_resources.get_distribution('apple-upscale').version
        return version
    except:
        return '0.0.0'

def check_compatibility():
    """Check if current UPSCALE version is compatible."""
    version = get_upscale_version()
    major, minor, patch = version.split('.')

    if int(major) == 0 and int(minor) == 1:
        # Compatible with 0.1.x
        return True
    else:
        # May need adjustments
        import warnings
        warnings.warn(
            f"UPSCALE version {version} may not be fully compatible. "
            f"Tested with 0.1.1"
        )
        return False

# Version-specific imports
def import_upscale_components():
    """Import UPSCALE components with version handling."""
    version = get_upscale_version()

    if version.startswith('0.1'):
        from upscale import MaskingManager, PruningManager
        from upscale.masking.importance import Importance
        from upscale.pruning.trace import Consumer
    else:
        # Future version handling
        raise ImportError(f"Unsupported UPSCALE version: {version}")

    return MaskingManager, PruningManager, Importance, Consumer
```

### 4.2 Fallback Mechanisms

```python
class RobustUPSCALEAwareSaliency(UPSCALEAwareSaliency):
    """Robust version with fallbacks."""

    def forward(self, x):
        """Compute importance with fallback."""
        try:
            # Try our advanced saliency
            return super().forward(x)
        except Exception as e:
            # Fallback to magnitude
            import warnings
            warnings.warn(
                f"Saliency computation failed: {e}. "
                f"Falling back to magnitude."
            )
            return torch.norm(x, dim=1, p='fro')

    def _extract_connections(self):
        """Extract connections with fallback."""
        try:
            super()._extract_connections()
        except Exception as e:
            # Create default connection matrix
            import warnings
            warnings.warn(
                f"Connection extraction failed: {e}. "
                f"Using default connections."
            )

            # Estimate based on model structure
            n_consumers = 10  # Default
            n_channels = self._estimate_channels()
            self._connection_matrix = torch.ones(n_consumers, n_channels) * 0.5

    def _estimate_channels(self):
        """Estimate number of channels from model."""
        for module in self.model.modules():
            if hasattr(module, 'out_channels'):
                return module.out_channels
        return 64  # Default
```

---

## 5. Integration Examples

### 5.1 Basic Usage

```python
# examples/basic_integration.py
import torch
import torchvision.models as models
from upscale import MaskingManager, PruningManager
from upscale_aware import UPSCALEAwareSaliency

# Load model
model = models.resnet18(pretrained=True)
sample_input = torch.randn(1, 3, 224, 224)

# Option 1: Direct usage
saliency = UPSCALEAwareSaliency(model, sample_input)
MaskingManager(model).importance(saliency).mask(amount=0.5)
PruningManager(model).compute([sample_input]).prune()

# Option 2: With custom weights
saliency = UPSCALEAwareSaliency(
    model=model,
    sample_input=sample_input,
    temperature=0.5,
    weights=(1.0, 0.3, 0.2, 0.1, 0.4)  # Custom weight balance
)
MaskingManager(model).importance(saliency).mask(amount=0.5)
```

### 5.2 Advanced Integration

```python
# examples/advanced_integration.py
from upscale_aware import UPSCALEAwareTrainer

# Full training pipeline
trainer = UPSCALEAwareTrainer(
    model=model,
    dataloader=train_loader,
    val_loader=val_loader,
    proxy_weight=0.001,
    sparsity_weight=0.0001,
    temperature_init=1.0,
    temperature_final=0.01,
    epochs=10
)

# Train with our proxy loss
trainer.train()

# Export pruned model using UPSCALE
pruned_model = trainer.export_with_upscale()

# Fine-tune (CRITICAL!)
trainer.fine_tune(pruned_model, epochs=5)
```

### 5.3 Comparison with Baselines

```python
# examples/comparison.py
import time

def compare_heuristics(model, input_tensor, amount=0.5):
    """Compare our heuristic with UPSCALE baselines."""
    from upscale.masking.importance import Magnitude, LAMP

    results = {}

    # Test each heuristic
    heuristics = {
        'magnitude': Magnitude(p='fro'),
        'lamp': LAMP(),
        'upscale_aware': UPSCALEAwareSaliency(model, input_tensor)
    }

    for name, heuristic in heuristics.items():
        model_copy = copy.deepcopy(model)

        # Measure pruning time
        start_time = time.time()

        mm = MaskingManager(model_copy)
        mm.importance(heuristic).mask(amount=amount)

        pm = PruningManager(model_copy)
        pm.compute([input_tensor]).prune()

        prune_time = time.time() - start_time

        # Measure inference time
        with torch.no_grad():
            start_time = time.time()
            for _ in range(100):
                _ = model_copy(input_tensor)
            inference_time = time.time() - start_time

        results[name] = {
            'prune_time': prune_time,
            'inference_time': inference_time,
            'model_size': sum(p.numel() for p in model_copy.parameters())
        }

    return results
```

---

## 6. Troubleshooting

### 6.1 Common Issues

#### Issue 1: Connection Extraction Fails

```python
# Solution: Manual connection specification
def manual_connection_matrix(n_consumers=10, n_channels=64):
    """Create connection matrix manually if extraction fails."""
    import warnings
    warnings.warn("Using manual connection matrix")

    # Create reasonable default
    A = torch.zeros(n_consumers, n_channels)

    # Assume each consumer uses random subset
    for i in range(n_consumers):
        n_used = torch.randint(n_channels // 4, n_channels // 2, (1,)).item()
        indices = torch.randperm(n_channels)[:n_used]
        A[i, indices] = 1.0

    return A
```

#### Issue 2: Version Incompatibility

```python
# Solution: Version-specific handling
def get_compatible_api():
    """Get API compatible with installed UPSCALE version."""
    try:
        from upscale import MaskingManager
        return MaskingManager
    except ImportError:
        # Older version might have different import
        try:
            from upscale.masking import MaskManager
            return MaskManager
        except ImportError:
            raise ImportError("Cannot find UPSCALE MaskingManager")
```

#### Issue 3: Memory Issues with Large Models

```python
# Solution: Batch processing
def process_large_model_in_batches(model, batch_size=10):
    """Process large models in batches to avoid memory issues."""
    all_saliencies = []

    # Process layers in batches
    for i in range(0, len(model), batch_size):
        batch = model[i:i+batch_size]
        saliency = compute_saliency_for_batch(batch)
        all_saliencies.append(saliency)

    return torch.cat(all_saliencies)
```

### 6.2 Debug Utilities

```python
# src/upscale_aware/debug.py
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

def debug_integration():
    """Debug integration with UPSCALE."""
    logger.info("Checking UPSCALE installation...")

    try:
        import upscale
        logger.info(f"UPSCALE version: {upscale.__version__}")
    except:
        logger.error("UPSCALE not installed")
        return False

    logger.info("Checking API compatibility...")

    try:
        from upscale import MaskingManager, PruningManager
        logger.info("Core APIs available")
    except:
        logger.error("Core APIs not found")
        return False

    logger.info("Testing basic workflow...")

    try:
        model = torch.nn.Conv2d(3, 64, 3)
        mm = MaskingManager(model)
        logger.info("MaskingManager initialized successfully")
    except Exception as e:
        logger.error(f"MaskingManager failed: {e}")
        return False

    return True

if __name__ == "__main__":
    if debug_integration():
        print("✅ Integration check passed")
    else:
        print("❌ Integration check failed")
```

---

## Integration Checklist

Before deploying your integration:

- [ ] UPSCALE version compatible (0.1.1 tested)
- [ ] Consumer connections extractable
- [ ] API compatibility verified
- [ ] Fallback mechanisms in place
- [ ] Memory usage acceptable
- [ ] Performance benchmarked
- [ ] Fine-tuning pipeline ready
- [ ] Documentation updated
- [ ] Tests passing with real data
- [ ] Comparison with baselines complete

Remember: The key to successful integration is maintaining UPSCALE's workflow while adding our enhancements transparently!