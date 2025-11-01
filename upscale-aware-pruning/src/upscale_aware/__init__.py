"""
UPSCALE-Aware Pruning Library

A differentiable pruning system that integrates with Apple's UPSCALE framework
to provide structure-aware channel pruning with minimal memory copies.

This library implements:
1. Proxy Loss: Differentiable approximation of MRAP objective
2. Structure-Aware Saliency: Multi-metric importance scoring
3. Scalable Layers: Training infrastructure with learnable channel importance

Copyright (C) 2025 - Academic Research Use Only
"""

__version__ = "0.1.0"
__author__ = "Research Team"

# Import only what exists for now
from . import constants

# These will be imported once implemented
# from .proxy_loss import ProxyLossModule, compute_proxy_loss
# from .saliency import StructureAwareSaliency, compute_saliency
# from .scalable_layers import ScalableConv2d, ScalableLinear
# from .trainer import UPSCALEAwareTrainer
# from .utils import extract_consumer_connections, create_adjacency_matrix

__all__ = [
    "constants",
    # Future exports
    # "ProxyLossModule",
    # "compute_proxy_loss",
    # "StructureAwareSaliency",
    # "compute_saliency",
    # "ScalableConv2d",
    # "ScalableLinear",
    # "UPSCALEAwareTrainer",
    # "extract_consumer_connections",
    # "create_adjacency_matrix"
]