"""VTV-FM: variational terminal-velocity closure, projected OT cost, and the
minimum-acceleration (cubic Hermite) bridge, for the latent-v1 regime.

References to equations are to the paper
"VTV-FM: Flow Matching through Variational Terminal-Velocity Closure" (NeurIPS 2026).
"""

from typing import Optional

import torch

from .optimal_transport import OTPlanSampler


def _bcast(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Reshape a [B] tensor to broadcast over x of shape [B, ...]."""
    return t.to(device=x.device, dtype=x.dtype).reshape(-1, *([1] * (x.dim() - 1)))


def terminal_velocity_closure(x0: torch.Tensor, v0: torch.Tensor, x1: torch.Tensor,
                              T: float) -> torch.Tensor:
    """Variational terminal-velocity closure, Eq. (5):
        v1* = 3 / (2T) (x1 - x0) - 1/2 v0
    """
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    return 1.5 * (x1 - x0) / T - 0.5 * v0


def projected_cost_matrix(x0: torch.Tensor, v0: torch.Tensor, x1: torch.Tensor,
                          T: float) -> torch.Tensor:
    """Projected transport cost, Eq. (6), for all source/target pairs:
        C*_T[i, j] = 3 / T * || (x1_j - x0_i) / T - v0_i ||^2
                   = 3 / T^3 * || x1_j - x0_i - T v0_i ||^2
    Returns an [m, n] matrix.
    """
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    src = (x0 + T * v0).reshape(x0.shape[0], -1)
    tgt = x1.reshape(x1.shape[0], -1)
    return (3.0 / T ** 3) * torch.cdist(src, tgt) ** 2


def full_boundary_cost_matrix(
    x0: torch.Tensor,
    v0: torch.Tensor,
    x1: torch.Tensor,
    v1: torch.Tensor,
    T: float,
) -> torch.Tensor:
    """Integrated squared-acceleration cost for all complete boundary pairs.

    This is Eq. (4), used when the target velocity is observed or can be
    computed from governing dynamics.  The result has shape ``[m, n]``.
    """
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    x0f, v0f = x0.reshape(x0.shape[0], -1), v0.reshape(v0.shape[0], -1)
    x1f, v1f = x1.reshape(x1.shape[0], -1), v1.reshape(v1.shape[0], -1)
    delta_x = x1f.unsqueeze(0) - x0f.unsqueeze(1)
    v0_pairs = v0f.unsqueeze(1)
    v1_pairs = v1f.unsqueeze(0)
    cost = (
        12.0 * delta_x.square().sum(dim=-1)
        - 12.0 * T * (delta_x * (v0_pairs + v1_pairs)).sum(dim=-1)
        + 4.0
        * T**2
        * (
            v0_pairs.square().sum(dim=-1)
            + (v0_pairs * v1_pairs).sum(dim=-1)
            + v1_pairs.square().sum(dim=-1)
        )
    ) / T**3
    return cost.clamp_min(0.0)


def bridge_hermite_cubic(
    x0, v0, x1, v1, tau, T
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Minimum-acceleration full-boundary bridge (Proposition 3.1).

    With normalized time tau = t / T and cubic Hermite basis h00, h10, h01, h11:
        x*_t = h00 x0 + h10 T v0 + h01 x1 + h11 T v1
        v*_t = (h00' x0 + h10' T v0 + h01' x1 + h11' T v1) / T
        a*_t = (h00'' x0 + h10'' T v0 + h01'' x1 + h11'' T v1) / T^2
    """
    T = float(T)
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")
    tau = _bcast(tau, x0)
    t2, t3 = tau * tau, tau * tau * tau
    Tv0, Tv1 = T * v0, T * v1

    xt = ((2 * t3 - 3 * t2 + 1) * x0 + (t3 - 2 * t2 + tau) * Tv0
          + (-2 * t3 + 3 * t2) * x1 + (t3 - t2) * Tv1)
    vt = ((6 * t2 - 6 * tau) * x0 + (3 * t2 - 4 * tau + 1) * Tv0
          + (-6 * t2 + 6 * tau) * x1 + (3 * t2 - 2 * tau) * Tv1) / T
    at = ((12 * tau - 6) * x0 + (6 * tau - 4) * Tv0
          + (-12 * tau + 6) * x1 + (6 * tau - 2) * Tv1) / (T * T)
    return xt, vt, at


class VTVFMatcher:
    """Mini-batch pairing and trajectory supervision for the latent-v1 regime
    (Algorithm 2).

    pairing="ot":          pairs are sampled from the Sinkhorn plan of C*_T (the VTV-FM setting).
    pairing="independent": pairs are the identity (no OT), for ablation.
    """

    def __init__(
        self,
        sigma_v0: float = 1.0,
        T: float = 1.0,
        pairing: str = "ot",
        ot_method: str = "sinkhorn",
        ot_reg: float = 0.05,
        ot_normalize_cost: bool = True,
        ot_replace: bool = True,
    ):
        if pairing not in ("ot", "independent"):
            raise ValueError(f"pairing must be 'ot' or 'independent', got '{pairing}'")
        if T <= 0:
            raise ValueError(f"T must be positive, got {T}")
        if sigma_v0 < 0:
            raise ValueError(f"sigma_v0 must be non-negative, got {sigma_v0}")
        self.sigma_v0 = float(sigma_v0)
        self.T = float(T)
        self.pairing = pairing
        self.replace = ot_replace
        self.ot_sampler = (
            OTPlanSampler(method=ot_method, reg=ot_reg, normalize_cost=ot_normalize_cost)
            if pairing == "ot" else None
        )

    def sample_v0_like(self, x0: torch.Tensor) -> torch.Tensor:
        """Source phase-space prior v0 ~ N(0, sigma^2 I), independent of x0 (Appendix D.2)."""
        return self.sigma_v0 * torch.randn_like(x0)

    def sample(self, x0: torch.Tensor, x1: torch.Tensor,
               tau: Optional[torch.Tensor] = None) -> dict[str, torch.Tensor]:
        """Pair the batch, complete v1 with the closure, and evaluate the bridge at tau.

        x0 : [B, ...] source positions, x1 : [B, ...] target samples,
        tau: [B] normalized times t / T; drawn from U(0, 1) if None.

        Returns a dict with the paired boundary tuple (x0, v0, x1, v1), the pair indices
        (pair_i, pair_j), tau, and the supervision (xt, vt, at).
        """
        B = x0.shape[0]
        v0 = self.sample_v0_like(x0)

        if self.pairing == "ot":
            cost = projected_cost_matrix(x0, v0, x1, self.T)
            i, j = self.ot_sampler.sample_pairs_from_cost(cost, B, replace=self.replace)
        else:
            i = torch.arange(B, device=x0.device)
            j = torch.arange(B, device=x1.device)

        x0m, v0m, x1m = x0[i], v0[i], x1[j]
        v1m = terminal_velocity_closure(x0m, v0m, x1m, self.T)

        if tau is None:
            tau = torch.rand(B, device=x0.device, dtype=x0.dtype)
        xt, vt, at = bridge_hermite_cubic(x0m, v0m, x1m, v1m, tau, self.T)

        return {
            "x0": x0m, "v0": v0m, "x1": x1m, "v1": v1m,
            "pair_i": i, "pair_j": j,
            "tau": tau, "xt": xt, "vt": vt, "at": at,
        }


class ObservedVTVFMatcher:
    """VTV-FM pairing and supervision when the terminal velocity is observed.

    Target positions and velocities remain paired.  Minibatch OT therefore
    matches each sampled source phase-space state to a target boundary state
    ``(x1, v1)`` using the full-boundary action cost.
    """

    def __init__(
        self,
        sigma_v0: float = 1.0,
        T: float = 1.0,
        ot_method: str = "sinkhorn",
        ot_reg: float = 0.05,
        ot_normalize_cost: bool = True,
        ot_replace: bool = True,
    ) -> None:
        if T <= 0:
            raise ValueError(f"T must be positive, got {T}")
        if sigma_v0 < 0:
            raise ValueError(f"sigma_v0 must be non-negative, got {sigma_v0}")
        self.sigma_v0 = float(sigma_v0)
        self.T = float(T)
        self.replace = ot_replace
        self.ot_sampler = OTPlanSampler(
            method=ot_method, reg=ot_reg, normalize_cost=ot_normalize_cost
        )

    def sample(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        v1: torch.Tensor,
        tau: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """Pair complete boundary states and evaluate their Hermite bridges."""
        if x1.shape != v1.shape:
            raise ValueError("x1 and v1 must have identical shapes")
        batch_size = x0.shape[0]
        v0 = self.sigma_v0 * torch.randn_like(x0)
        cost = full_boundary_cost_matrix(x0, v0, x1, v1, self.T)
        i, j = self.ot_sampler.sample_pairs_from_cost(
            cost, batch_size, replace=self.replace
        )
        x0m, v0m, x1m, v1m = x0[i], v0[i], x1[j], v1[j]
        if tau is None:
            tau = torch.rand(batch_size, device=x0.device, dtype=x0.dtype)
        xt, vt, at = bridge_hermite_cubic(x0m, v0m, x1m, v1m, tau, self.T)
        return {
            "x0": x0m,
            "v0": v0m,
            "x1": x1m,
            "v1": v1m,
            "pair_i": i,
            "pair_j": j,
            "tau": tau,
            "xt": xt,
            "vt": vt,
            "at": at,
        }
