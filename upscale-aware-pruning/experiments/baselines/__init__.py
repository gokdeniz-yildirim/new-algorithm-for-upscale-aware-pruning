"""
Real Baseline Pruning Methods
==============================

This module contains REAL implementations of baseline pruning methods:
- LAMP: Layer-Adaptive Magnitude-based Pruning
- FPGM: Filter Pruning via Geometric Median
- HRank: Filter Pruning using High-Rank Feature Maps

These are NOT mocks or shortcuts - they are actual implementations
based on the original papers.
"""

from .lamp import (
    LAMPPruning,
    compute_lamp_importance,
    apply_lamp_pruning
)

from .fpgm import (
    FPGMPruning,
    compute_fpgm_importance,
    apply_fpgm_pruning
)

from .hrank import (
    HRankPruning,
    compute_hrank_importance,
    apply_hrank_pruning
)

__all__ = [
    # LAMP
    'LAMPPruning',
    'compute_lamp_importance',
    'apply_lamp_pruning',
    # FPGM
    'FPGMPruning',
    'compute_fpgm_importance',
    'apply_fpgm_pruning',
    # HRank
    'HRankPruning',
    'compute_hrank_importance',
    'apply_hrank_pruning'
]