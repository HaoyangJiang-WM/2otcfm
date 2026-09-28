"""Samplers for the learned phase-space dynamics (Section 3.4, Appendix E.6):

    dx/dt = v,    dv/dt = a_theta(x, v, t / T),

integrated from (x0, v0) ~ mu_0 over [0, T]; the sample is x_T.
Fixed-step solvers use dt = T / N and t_k = k dt.
"""

from typing import Optional

import torch
import torch.nn as nn


class AccelerationField(nn.Module):
    """Wraps the network as a_theta(x, v, tau) and counts function evaluations (NFE).

    The network takes the phase-space state z = [x, v] (concatenated along channels)
    and the normalized time tau = t / T, and returns the acceleration.
    If class labels are given and guidance_scale != 1, classifier-free guidance is
    applied (null label = num_classes); each NFE then runs two forward passes.
    """

    def __init__(self, model: nn.Module, labels: Optional[torch.Tensor] = None,
                 guidance_scale: float = 1.0, num_classes: int = 10):
        super().__init__()
        self.model = model
        self.labels = labels
        self.guidance_scale = float(guidance_scale)
        self.num_classes = num_classes
        self.nfe = 0

    def forward(self, x: torch.Tensor, v: torch.Tensor, tau) -> torch.Tensor:
        self.nfe += 1
        B = x.shape[0]
        if not torch.is_tensor(tau):
            tau = torch.tensor(float(tau), device=x.device, dtype=x.dtype)
        if tau.dim() == 0:
            tau = tau.expand(B)
        z = torch.cat([x, v], dim=1)
        if self.labels is None or self.guidance_scale == 1.0:
            return self.model(tau, z, y=self.labels)
        a_c = self.model(tau, z, y=self.labels)
        null = torch.full((B,), self.num_classes, device=x.device, dtype=torch.long)
        a_u = self.model(tau, z, y=null)
        return a_u + self.guidance_scale * (a_c - a_u)


@torch.no_grad()
def euler_sample(field, x, v, steps: int, T: float = 1.0):
    """Explicit Euler on z = (x, v): x += dt v, v += dt a."""
    dt = T / steps
    for k in range(steps):
        a = field(x, v, k / steps)
        x, v = x + dt * v, v + dt * a
    return x, v


@torch.no_grad()
def heun_sample(field, x, v, steps: int, T: float = 1.0):
    """Heun's method (Appendix E.6)."""
    dt = T / steps
    for k in range(steps):
        a_k = field(x, v, k / steps)
        x_tilde = x + dt * v
        v_tilde = v + dt * a_k
        a_tilde = field(x_tilde, v_tilde, (k + 1) / steps)
        x = x + 0.5 * dt * (v + v_tilde)
        v = v + 0.5 * dt * (a_k + a_tilde)
    return x, v


@torch.no_grad()
def taylor2_sample(field, x, v, steps: int, T: float = 1.0):
    """Second-order Taylor solver (Appendix E.6)."""
    dt = T / steps
    for k in range(steps):
        a_k = field(x, v, k / steps)
        x = x + dt * v + 0.5 * dt * dt * a_k
        v = v + dt * a_k
    return x, v


@torch.no_grad()
def verlet_sample(field, x, v, steps: int, T: float = 1.0):
    """Velocity Verlet solver (Section 3.4, Appendix E.6).

    a_k       = a_theta(x_k, v_k, t_k / T)
    x_{k+1}   = x_k + dt v_k + dt^2 / 2 a_k
    a_{k+1}   = a_theta(x_{k+1}, v_k + dt a_k, t_{k+1} / T)
    v_{k+1}   = v_k + dt / 2 (a_k + a_{k+1})

    Two function evaluations per step (2N in total).
    """
    dt = T / steps
    for k in range(steps):
        a_k = field(x, v, k / steps)
        x_next = x + dt * v + 0.5 * dt * dt * a_k
        v_bar = v + dt * a_k
        a_next = field(x_next, v_bar, (k + 1) / steps)
        v = v + 0.5 * dt * (a_k + a_next)
        x = x_next
    return x, v


@torch.no_grad()
def dopri5_sample(field, x, v, T: float = 1.0, atol: float = 1e-4, rtol: float = 1e-4):
    """Adaptive Dormand-Prince (torchdiffeq) on z = (x, v) over t in [0, T]."""
    from torchdiffeq import odeint

    c = x.shape[1]

    def rhs(t, z):
        xs, vs = z[:, :c], z[:, c:]
        return torch.cat([vs, field(xs, vs, t / T)], dim=1)

    z0 = torch.cat([x, v], dim=1)
    t_span = torch.tensor([0.0, float(T)], device=x.device, dtype=x.dtype)
    zT = odeint(rhs, z0, t_span, method="dopri5", atol=atol, rtol=rtol)[-1]
    return zT[:, :c], zT[:, c:]


FIXED_STEP_SAMPLERS = {
    "euler": euler_sample,
    "heun": heun_sample,
    "taylor2": taylor2_sample,
    "verlet": verlet_sample,
}


def _validate_integration_arguments(steps: int, T: float) -> None:
    if steps < 1:
        raise ValueError(f"steps must be at least 1, got {steps}")
    if T <= 0:
        raise ValueError(f"T must be positive, got {T}")


def sample(field, x0, v0, sampler: str = "verlet", steps: int = 100, T: float = 1.0,
           atol: float = 1e-4, rtol: float = 1e-4):
    """Integrate from (x0, v0) and return (x_T, v_T)."""
    _validate_integration_arguments(steps, T)
    if sampler == "dopri5":
        return dopri5_sample(field, x0, v0, T=T, atol=atol, rtol=rtol)
    if sampler not in FIXED_STEP_SAMPLERS:
        raise ValueError(f"Unknown sampler '{sampler}'; choose from "
                         f"{sorted(FIXED_STEP_SAMPLERS) + ['dopri5']}")
    return FIXED_STEP_SAMPLERS[sampler](field, x0, v0, steps, T)
