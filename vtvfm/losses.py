"""Training objectives for VTV-FM.

The primary acceleration-matching loss is a standard mean-squared error.  This
module contains the optional phase-space consistency and acceleration-
divergence matching (ADM) regularizers from Sections 3.4, E.4, and E.5 of the
paper.  Keeping these terms separate from the training loop makes their
normalization and autograd requirements explicit and independently testable.
"""

from typing import Literal

import torch

ProbeDistribution = Literal["rademacher", "gaussian"]


def local_consistency_losses(
    x_t: torch.Tensor,
    v_t: torch.Tensor,
    a_t: torch.Tensor,
    x_next: torch.Tensor,
    v_next: torch.Tensor,
    dt: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the velocity and position consistency losses (Eqs. 10a-10b).

    ``dt`` must be broadcastable to the state tensors.  In image experiments
    it therefore has shape ``[batch, 1, 1, 1]``.
    """
    velocity_residual = v_next - v_t - dt * a_t
    position_residual = x_next - x_t - dt * v_t - 0.5 * dt.square() * a_t
    return velocity_residual.square().mean(), position_residual.square().mean()


def hutchinson_velocity_divergence(
    acceleration: torch.Tensor,
    state: torch.Tensor,
    position_channels: int,
    num_probes: int = 1,
    probe: ProbeDistribution = "rademacher",
) -> torch.Tensor:
    """Estimate ``div_v a_theta`` for each sample with Hutchinson probes.

    ``state`` is the concatenated phase-space tensor ``[x, v]`` and must have
    ``requires_grad=True``.  The returned tensor has one scalar per batch item.
    ``create_graph=True`` is required because the estimate is differentiated
    again while optimizing ADM.
    """
    if num_probes < 1:
        raise ValueError("num_probes must be at least 1")
    if probe not in ("rademacher", "gaussian"):
        raise ValueError(f"Unknown probe distribution: {probe}")
    if not state.requires_grad:
        raise ValueError("state must require gradients for divergence estimation")

    divergence = torch.zeros(
        acceleration.shape[0], device=acceleration.device, dtype=acceleration.dtype
    )
    for _ in range(num_probes):
        if probe == "rademacher":
            epsilon = torch.empty_like(acceleration).bernoulli_(0.5).mul_(2).sub_(1)
        else:
            epsilon = torch.randn_like(acceleration)
        state_gradient = torch.autograd.grad(
            (acceleration * epsilon).sum(), state, create_graph=True
        )[0]
        velocity_gradient = state_gradient[:, position_channels:]
        divergence += (velocity_gradient * epsilon).flatten(1).sum(dim=1)
    return divergence / float(num_probes)


def acceleration_divergence_loss(
    acceleration: torch.Tensor,
    state: torch.Tensor,
    tau: torch.Tensor,
    position_channels: int,
    horizon: float,
    num_probes: int = 1,
    probe: ProbeDistribution = "rademacher",
    target: float = -3.0,
) -> torch.Tensor:
    """Return normalized acceleration-divergence matching loss (Eq. 11).

    The latent-terminal-velocity regime uses target ``-3``.  For an observed,
    fixed terminal velocity, Appendix E.5 gives target ``-4`` instead.
    """
    divergence = hutchinson_velocity_divergence(
        acceleration,
        state,
        position_channels=position_channels,
        num_probes=num_probes,
        probe=probe,
    )
    state_dimension = acceleration[0].numel()
    remaining_time = (1.0 - tau) * float(horizon)
    normalized_divergence = remaining_time * divergence / state_dimension
    return (normalized_divergence - target).square().mean()
