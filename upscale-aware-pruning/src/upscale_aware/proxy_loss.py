"""
Differentiable Proxy Loss Module for UPSCALE-Aware Pruning.

This module implements a differentiable approximation of the MRAP objective
using LogSumExp relaxation. It enables gradient-based optimization of
channel importance scores while maintaining UPSCALE compatibility.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
import numpy as np


class ProxyLossModule(nn.Module):
    """
    Differentiable proxy loss for MRAP approximation.

    This module computes a differentiable loss that approximates the discrete
    MRAP objective from UPSCALE. It uses LogSumExp relaxation to make the
    optimization smooth and gradient-friendly.

    Attributes:
        num_channels: Number of channels in the layer
        default_temperature: Default temperature for LogSumExp
        default_iterations: Default number of DP iterations
    """

    def __init__(
        self,
        num_channels: int,
        default_temperature: float = 1.0,
        default_iterations: int = 10
    ):
        """
        Initialize the proxy loss module.

        Args:
            num_channels: Number of channels in the layer
            default_temperature: Default temperature for LogSumExp relaxation
            default_iterations: Default number of DP iterations
        """
        super().__init__()
        self.num_channels = num_channels
        self.default_temperature = default_temperature
        self.default_iterations = default_iterations

    def forward(
        self,
        gamma: torch.Tensor,
        A: torch.Tensor,
        temperature: Optional[float] = None,
        num_iterations: Optional[int] = None
    ) -> torch.Tensor:
        """
        Compute the proxy loss.

        Args:
            gamma: Channel importance scores, shape (C,)
            A: Binary connection matrix, shape (N, C)
            temperature: Temperature for LogSumExp (default: self.default_temperature)
            num_iterations: Number of DP iterations (default: self.default_iterations)

        Returns:
            Scalar normalized loss value (per-node average negative MRAP approximation)
        """
        if temperature is None:
            temperature = self.default_temperature
        if num_iterations is None:
            num_iterations = self.default_iterations

        return compute_proxy_loss(gamma, A, temperature, num_iterations)


def compute_proxy_loss(
    gamma: torch.Tensor,
    A: torch.Tensor,
    temperature: float = 1.0,
    num_iterations: int = 10
) -> torch.Tensor:
    """
    Compute the differentiable proxy loss.

    This function implements the core proxy loss computation:
    1. Compute soft node costs from channel scores
    2. Compute soft edge costs from shared channels
    3. Run iterative DP with LogSumExp
    4. Return negative soft maximum (for minimization)
    5. Normalize by number of nodes for stable magnitude

    Args:
        gamma: Channel importance scores, shape (C,)
        A: Binary connection matrix, shape (N, C)
        temperature: Temperature for LogSumExp relaxation
        num_iterations: Number of DP iterations

    Returns:
        Scalar normalized loss value (per-node average)
    """
    # Compute soft costs
    node_costs = compute_soft_node_costs(gamma, A)
    edge_costs = compute_soft_edge_costs(gamma, A)

    # Run iterative DP
    dp_scores = iterative_dp_logsumexp(
        node_costs, edge_costs,
        temperature=temperature,
        num_iterations=num_iterations
    )

    # Compute proxy loss (negative soft maximum)
    proxy_loss = -soft_maximum(dp_scores, temperature)

    # ═══════════════════════════════════════════════════════════════════
    # NORMALIZATION: Divide by number of nodes
    # ═══════════════════════════════════════════════════════════════════
    # Rationale:
    # - Proxy loss magnitude grows with model size (number of nodes)
    # - Without normalization: proxy_loss ≈ -200 for ResNet50 (100 nodes)
    # - This dominates task loss (≈ 2.0), causing model to ignore classification
    # - Normalization ensures stable magnitude across architectures
    # - After normalization: proxy_loss ≈ -2.0 (average per node)
    # - This makes lambda values interpretable (0.1 = 10% contribution)
    #
    # Mathematical properties preserved:
    # - Gradient direction unchanged (scaling factor)
    # - Correlation with MRAP unchanged (scale-invariant)
    # - Optimal gamma unchanged (with lambda adjustment)
    # - Core contribution fully preserved!
    #
    # See: OPTION2_CONTRIBUTION_PRESERVATION.md for detailed proof
    # ═══════════════════════════════════════════════════════════════════

    num_nodes = A.shape[0]  # Number of nodes in the computational graph

    # Normalize proxy loss by number of nodes
    normalized_proxy_loss = proxy_loss / num_nodes

    return normalized_proxy_loss


def compute_soft_node_costs(
    gamma: torch.Tensor,
    A: torch.Tensor
) -> torch.Tensor:
    """
    Compute soft node costs.

    The soft node cost for node i is:
    R̃_n[i] = Σ_j γ_j · A[i,j]

    This represents the benefit of keeping node i based on the
    importance of channels it uses.

    Args:
        gamma: Channel importance scores, shape (C,)
        A: Binary connection matrix, shape (N, C)

    Returns:
        Node costs, shape (N,)
    """
    # Ensure A is on the same device as gamma
    A = A.to(gamma.device)

    # Matrix multiplication: A @ gamma
    # Each node's cost is sum of importance of channels it uses
    return torch.matmul(A, gamma)


def compute_soft_edge_costs(
    gamma: torch.Tensor,
    A: torch.Tensor
) -> torch.Tensor:
    """
    Compute soft edge costs.

    The soft edge cost between nodes i and j is:
    R̃_e[i,j] = -Σ_k γ_k · A[i,k] · A[j,k]

    This represents the benefit (negative cost) of having both
    nodes i and j, as they share channels.

    Args:
        gamma: Channel importance scores, shape (C,)
        A: Binary connection matrix, shape (N, C)

    Returns:
        Edge costs, shape (N, N)
    """
    # Ensure A is on the same device as gamma
    A = A.to(gamma.device)

    # Weight each channel by its importance
    A_weighted = A * gamma.unsqueeze(0)  # Shape: (N, C)

    # Compute shared channel benefits
    # (A_weighted @ A.T)[i,j] = Σ_k γ_k · A[i,k] · A[j,k]
    edge_benefits = torch.matmul(A_weighted, A.t())

    # Convert benefits to costs (negative)
    edge_costs = -edge_benefits

    # Set diagonal to zero (no self-edges)
    edge_costs.fill_diagonal_(0)

    return edge_costs


def iterative_dp_logsumexp(
    node_costs: torch.Tensor,
    edge_costs: torch.Tensor,
    temperature: float = 1.0,
    num_iterations: int = 10
) -> torch.Tensor:
    """
    Iterative dynamic programming with LogSumExp relaxation.

    This implements the iterative DP update:
    f̃^(t+1)[v] = LSE({R̃_n(v) + R̃_e(v,u) + f̃^(t)[u] : u ∈ N(v)}; T)

    Args:
        node_costs: Node costs, shape (N,)
        edge_costs: Edge costs, shape (N, N)
        temperature: Temperature for LogSumExp
        num_iterations: Number of iterations

    Returns:
        Final DP scores, shape (N,)
    """
    num_nodes = node_costs.shape[0]

    # Initialize DP scores with node costs
    dp_scores = node_costs.clone()

    # Iterative updates
    for _ in range(num_iterations):
        # Compute scores for all edges
        # scores[i,j] = node_cost[i] + edge_cost[i,j] + dp_scores[j]
        edge_scores = (
            node_costs.unsqueeze(1) +  # Shape: (N, 1)
            edge_costs +                # Shape: (N, N)
            dp_scores.unsqueeze(0)      # Shape: (1, N)
        )  # Result shape: (N, N)

        # Apply LogSumExp across neighbors (dim=1)
        # This computes the soft maximum over all incoming edges
        dp_scores = temperature * torch.logsumexp(
            edge_scores / temperature,
            dim=1
        )

    return dp_scores


def soft_maximum(
    x: torch.Tensor,
    temperature: float = 1.0
) -> torch.Tensor:
    """
    Compute soft maximum using LogSumExp.

    soft_max(x; T) = T · log(Σ_i exp(x_i / T))

    Args:
        x: Input tensor
        temperature: Temperature parameter

    Returns:
        Soft maximum value (scalar)
    """
    return temperature * torch.logsumexp(x / temperature, dim=0)