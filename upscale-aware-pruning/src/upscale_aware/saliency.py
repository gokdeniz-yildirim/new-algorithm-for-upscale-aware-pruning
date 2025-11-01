"""
Structure-Aware Saliency Module for UPSCALE-Aware Pruning.

This module implements multi-metric saliency computation that combines:
1. Task importance (gradient-based)
2. Structural benefit (MRAP impact)
3. Degree centrality (channel popularity)
4. Betweenness centrality (bridge importance)
5. Sharing quality (consumer diversity)

CRITICAL: Implementation follows STRICT TDD with REAL data only!
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class StructureAwareSaliency:
    """Main saliency computation module combining all metrics.

    Args:
        weights: Tuple of (w_task, w_benefit, w_degree, w_between, w_share)
                Default: (1.0, 0.5, 0.2, 0.1, 0.2)
    """

    def __init__(
        self,
        weights: Tuple[float, float, float, float, float] = (1.0, 0.5, 0.2, 0.1, 0.2)
    ):
        """Initialize with metric weights."""
        self.weights = weights

    def compute_saliency(
        self,
        model: nn.Module,
        gamma: torch.Tensor,
        A: torch.Tensor,
        task_loss_fn: nn.Module,
        sample_input: torch.Tensor,
        target: torch.Tensor,
        layer: Optional[nn.Module] = None
    ) -> torch.Tensor:
        """Compute combined saliency scores.

        Args:
            model: Neural network model
            gamma: Channel importance scores, shape (C,)
            A: Consumer connection matrix, shape (N, C)
            task_loss_fn: Loss function for task importance
            sample_input: Input sample for gradient computation
            target: Target label for loss computation
            layer: Specific layer to analyze (default: first conv)

        Returns:
            Combined saliency scores, shape (C,)
        """
        # Get layer if not specified
        if layer is None:
            if hasattr(model, 'conv1'):
                layer = model.conv1  # Default to first conv for ResNet
            else:
                raise ValueError("No layer specified and no conv1 found in model")

        # Ensure A is on the same device as gamma
        A = A.to(gamma.device)

        # Compute individual metrics
        S_task = compute_task_importance(model, layer, task_loss_fn, sample_input, target)
        B_struct = compute_structural_benefit(gamma, A, None, 1.0)  # Simplified for now
        C_degree = compute_degree_centrality(A)
        C_between = compute_betweenness_centrality(A)
        Q_share = compute_sharing_quality(A)

        # Ensure all metrics are on the same device as gamma
        S_task = S_task.to(gamma.device)
        B_struct = B_struct.to(gamma.device)
        C_degree = C_degree.to(gamma.device)
        C_between = C_between.to(gamma.device)
        Q_share = Q_share.to(gamma.device)

        # Combine metrics using weights
        # S(j) = w_task·S_task(j) - w_benefit·B_struct(j) + w_degree·C_degree(j)
        #        + w_between·C_between(j) + w_share·Q_share(j)
        saliency = (
            self.weights[0] * S_task -
            self.weights[1] * B_struct +
            self.weights[2] * C_degree +
            self.weights[3] * C_between +
            self.weights[4] * Q_share
        )

        return saliency


def compute_task_importance(
    model: nn.Module,
    layer: nn.Module,
    task_loss_fn: nn.Module,
    sample_input: torch.Tensor,
    target: torch.Tensor
) -> torch.Tensor:
    """Compute task importance based on gradients.

    S_task(j) = ||∇_θⱼ L_task||₂

    Args:
        model: Neural network model
        layer: Layer to compute importance for
        task_loss_fn: Loss function
        sample_input: Input sample
        target: Target label

    Returns:
        Task importance scores per channel, shape (C,)
    """
    # Enable gradients
    model.zero_grad()
    layer.weight.requires_grad_(True)

    # Forward pass
    output = model(sample_input)
    loss = task_loss_fn(output, target)

    # Backward pass
    loss.backward()

    # Get gradients and compute L2 norm per channel
    if layer.weight.grad is not None:
        # Shape: (out_channels, in_channels, H, W) for Conv2d
        grad = layer.weight.grad

        # ═══════════════════════════════════════════════════════════════════
        # CRITICAL FIX: Detach gradients to prevent backprop through weights
        # ═══════════════════════════════════════════════════════════════════
        # Rationale:
        # - We use gradients as a MEASURE of importance (read-only)
        # - We DON'T want to backprop through the gradient computation itself
        # - Without .detach(), saliency_loss depends on weights
        # - This causes optimizer to update weights for WRONG objective
        # - With .detach(), saliency_loss only depends on gamma (correct!)
        #
        # Effect:
        # - Before: total_loss = task_loss + λ * saliency_loss(weights, gamma)
        # - After: total_loss = task_loss + λ * saliency_loss(gamma)
        # - Weights updated ONLY for task_loss (correct!)
        # - Gamma updated for task_loss + saliency_loss (correct!)
        # ═══════════════════════════════════════════════════════════════════

        grad = grad.detach()  # ← CRITICAL: Detach to prevent weight corruption!

        # ═══════════════════════════════════════════════════════════════════

        # Compute L2 norm across all dimensions except output channels
        importance = grad.view(grad.shape[0], -1).norm(dim=1)
    else:
        # Fallback if no gradients
        # Get device from the layer's weight
        device = layer.weight.device if hasattr(layer, 'weight') else sample_input.device
        if hasattr(layer, 'out_channels'):
            importance = torch.zeros(layer.out_channels, device=device)
        elif hasattr(layer, 'out_features'):
            importance = torch.zeros(layer.out_features, device=device)
        else:
            raise ValueError("Layer must have out_channels or out_features attribute")

    return importance


def compute_structural_benefit(
    gamma: torch.Tensor,
    A: torch.Tensor,
    proxy_loss_module: Optional[nn.Module],
    temperature: float = 1.0
) -> torch.Tensor:
    """Compute structural benefit (MRAP impact).

    B_struct(j) = MRAP~(G; γ) - MRAP~(G; γ \\ {j})

    Args:
        gamma: Channel importance scores, shape (C,)
        A: Consumer connection matrix, shape (N, C)
        proxy_loss_module: Module to compute proxy loss (optional)
        temperature: LogSumExp temperature

    Returns:
        Structural benefit per channel, shape (C,)
    """
    n_channels = gamma.shape[0]
    benefits = torch.zeros(n_channels, device=gamma.device)

    # Ensure A is on the same device as gamma
    A = A.to(gamma.device)

    if proxy_loss_module is not None:
        # Compute baseline MRAP
        baseline_loss = proxy_loss_module(gamma, A, temperature)

        # Compute MRAP without each channel
        for j in range(n_channels):
            # Create mask with channel j removed
            gamma_masked = gamma.clone()
            gamma_masked[j] = 0

            # Compute MRAP without channel j
            loss_without_j = proxy_loss_module(gamma_masked, A, temperature)

            # Benefit is the difference (higher is better)
            # Note: losses are negative, so we compute without - baseline
            # This gives positive values when removing channel decreases performance
            benefits[j] = abs(loss_without_j - baseline_loss).item()
    else:
        # Simplified version without proxy loss module
        # Use degree as proxy for structural importance
        benefits = A.sum(dim=0) / A.sum()

    return benefits


def compute_degree_centrality(A: torch.Tensor) -> torch.Tensor:
    """Compute degree centrality for channels.

    C_degree(j) = Σᵢ A[i,j] / max_k(Σᵢ A[i,k])

    Args:
        A: Consumer connection matrix, shape (N, C)

    Returns:
        Normalized degree centrality, shape (C,)
    """
    # Sum connections per channel
    degrees = A.sum(dim=0)

    # Normalize by maximum degree
    max_degree = degrees.max()
    if max_degree > 0:
        centrality = degrees / max_degree
    else:
        centrality = torch.zeros_like(degrees)

    return centrality


def compute_betweenness_centrality(A: torch.Tensor) -> torch.Tensor:
    """Compute betweenness centrality for channels.

    C_between(j) = Σ_{s≠j≠t} (σ_st(j) / σ_st)

    Where σ_st is the number of shortest paths from s to t,
    and σ_st(j) is the number that pass through j.

    Args:
        A: Consumer connection matrix, shape (N, C)

    Returns:
        Normalized betweenness centrality, shape (C,)
    """
    n_nodes, n_channels = A.shape
    betweenness = torch.zeros(n_channels, device=A.device)

    # Simplified betweenness: channels that connect many nodes
    # For each pair of channels, check if they share nodes
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            # Check which nodes use both channels
            shared_nodes = (A[:, i] > 0) & (A[:, j] > 0)
            if shared_nodes.any():
                # This channel connects these two
                betweenness[i] += shared_nodes.sum().float().to(betweenness.device)
                betweenness[j] += shared_nodes.sum().float().to(betweenness.device)

    # Normalize
    if betweenness.max() > 0:
        betweenness = betweenness / betweenness.max()

    return betweenness


def compute_sharing_quality(A: torch.Tensor) -> torch.Tensor:
    """Compute sharing quality (consumer uniformity).

    Q_share(j) = 1 - 4 * variance({A[:, j]})

    This maps variance to a quality score:
    - Variance = 0 (uniform) → Quality = 1 (best)
    - Variance = 0.25 (half/half) → Quality = 0 (worst)
    - Variance ∈ (0, 0.25) → Quality ∈ (0, 1)

    Higher quality means more uniform sharing (more desirable for MRAP).

    Args:
        A: Consumer connection matrix, shape (N, C)

    Returns:
        Sharing quality scores, shape (C,)
    """
    # Compute variance of usage per channel
    # Use unbiased=False to get population variance (divides by N not N-1)
    # This gives the theoretical maximum of 0.25 for p=0.5
    variances = A.var(dim=0, unbiased=False)

    # Convert variance to quality score
    # Max variance for binary data is 0.25 (when p=0.5)
    # Quality = 1 - (variance / max_variance) = 1 - 4*variance
    quality_scores = 1.0 - 4.0 * variances

    # Ensure quality scores are in [0, 1] range
    # (should already be, but clip for numerical stability)
    quality_scores = torch.clamp(quality_scores, min=0.0, max=1.0)

    return quality_scores
