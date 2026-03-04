"""Implements Conditional Flow Matcher Losses."""

# Author: Alex Tong
#         Kilian Fatras
#         +++
# License: MIT License

import math
import warnings
from typing import Optional, Union

import torch

from .optimal_transport_2nd import OTPlanSampler


def pad_t_like_x(t, x):
    """Function to reshape the time vector t by the number of dimensions of x.

    Parameters
    ----------
    x : Tensor, shape (bs, *dim)
        represents the source minibatch
    t : FloatTensor, shape (bs)

    Returns
    -------
    t : Tensor, shape (bs, number of x dimensions)

    Example
    -------
    x: Tensor (bs, C, W, H)
    t: Vector (bs)
    pad_t_like_x(t, x): Tensor (bs, 1, 1, 1)
    """
    if isinstance(t, (float, int)):
        return t
    return t.reshape(-1, *([1] * (x.dim() - 1)))


class ConditionalFlowMatcher:
    """Base class for conditional flow matching methods. This class implements the independent
    conditional flow matching methods from [1] and serves as a parent class for all other flow
    matching methods.

    It implements:
    - Drawing data from gaussian probability path N(t * x1 + (1 - t) * x0, sigma) function
    - conditional flow matching ut(x1|x0) = x1 - x0
    - score function $\nabla log p_t(x|x0, x1)$
    """

    def __init__(self, sigma: Union[float, int] = 0.0):
        r"""Initialize the ConditionalFlowMatcher class.

        It requires the hyper-parameter $\sigma$.
                Parameters
                ----------
                sigma : Union[float, int]
        """
        self.sigma = sigma

    def compute_mu_t(self, x0, x1, t):
        """
        Compute the mean of the probability path N(t * x1 + (1 - t) * x0, sigma), see (Eq.14) [1].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t : FloatTensor, shape (bs)

        Returns
        -------
        mean mu_t: t * x1 + (1 - t) * x0

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        t = pad_t_like_x(t, x0)
        return t * x1 + (1 - t) * x0

    def compute_sigma_t(self, t):
        """
        Compute the standard deviation of the probability path N(t * x1 + (1 - t) * x0, sigma), see (Eq.14) [1].

        Parameters
        ----------
        t : FloatTensor, shape (bs)

        Returns
        -------
        standard deviation sigma

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        del t
        return self.sigma

    def sample_xt(self, x0, x1, t, epsilon):
        """
        Draw a sample from the probability path N(t * x1 + (1 - t) * x0, sigma), see (Eq.14) [1].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t : FloatTensor, shape (bs)
        epsilon : Tensor, shape (bs, *dim)
            noise sample from N(0, 1)

        Returns
        -------
        xt : Tensor, shape (bs, *dim)

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        mu_t = self.compute_mu_t(x0, x1, t)
        sigma_t = self.compute_sigma_t(t)
        sigma_t = pad_t_like_x(sigma_t, x0)
        return mu_t + sigma_t * epsilon

    def compute_conditional_flow(self, x0, x1, t, xt):
        """
        Compute the conditional vector field ut(x1|x0) = x1 - x0, see Eq.(15) [1].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t : FloatTensor, shape (bs)
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn from probability path pt

        Returns
        -------
        ut : conditional vector field ut(x1|x0) = x1 - x0

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        del t, xt
        return x1 - x0

    def sample_noise_like(self, x):
        return torch.randn_like(x)

    def sample_location_and_conditional_flow(self, x0, x1, t=None, return_noise=False):
        """
        Compute the sample xt (drawn from N(t * x1 + (1 - t) * x0, sigma))
        and the conditional vector field ut(x1|x0) = x1 - x0, see Eq.(15) [1].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        (optionally) t : Tensor, shape (bs)
            represents the time levels
            if None, drawn from uniform [0,1]
        return_noise : bool
            return the noise sample epsilon


        Returns
        -------
        t : FloatTensor, shape (bs)
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn from probability path pt
        ut : conditional vector field ut(x1|x0) = x1 - x0
        (optionally) eps: Tensor, shape (bs, *dim) such that xt = mu_t + sigma_t * epsilon

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        if t is None:
            t = torch.rand(x0.shape[0]).type_as(x0)
        assert len(t) == x0.shape[0], "t has to have batch size dimension"

        eps = self.sample_noise_like(x0)
        xt = self.sample_xt(x0, x1, t, eps)
        ut = self.compute_conditional_flow(x0, x1, t, xt)
        if return_noise:
            return t, xt, ut, eps
        else:
            return t, xt, ut

    def compute_lambda(self, t):
        """Compute the lambda function, see Eq.(23) [3].

        Parameters
        ----------
        t : FloatTensor, shape (bs)

        Returns
        -------
        lambda : score weighting function

        References
        ----------
        [4] Simulation-free Schrodinger bridges via score and flow matching, Preprint, Tong et al.
        """
        sigma_t = self.compute_sigma_t(t)
        return 2 * sigma_t / (self.sigma**2 + 1e-8)


class ExactOptimalTransportConditionalFlowMatcher(ConditionalFlowMatcher):
    """Child class for optimal transport conditional flow matching method.

    This class implements the OT-CFM methods from [1] and inherits the ConditionalFlowMatcher
    parent class.

    It overrides the sample_location_and_conditional_flow.
    """

    def __init__(self, sigma: Union[float, int] = 0.0):
        r"""Initialize the ConditionalFlowMatcher class.

        It requires the hyper-parameter $\sigma$.
                Parameters
                ----------
                sigma : Union[float, int]
                ot_sampler: exact OT method to draw couplings (x0, x1) (see Eq.(17) [1]).
        """
        super().__init__(sigma)
        self.ot_sampler = OTPlanSampler(method="exact")

    def sample_location_and_conditional_flow(self, x0, x1, t=None, return_noise=False):
        r"""
        Compute the sample xt (drawn from N(t * x1 + (1 - t) * x0, sigma))
        and the conditional vector field ut(x1|x0) = x1 - x0, see Eq.(15) [1]
        with respect to the minibatch OT plan $\Pi$.

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        (optionally) t : Tensor, shape (bs)
            represents the time levels
            if None, drawn from uniform [0,1]
        return_noise : bool
            return the noise sample epsilon

        Returns
        -------
        t : FloatTensor, shape (bs)
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn from probability path pt
        ut : conditional vector field ut(x1|x0) = x1 - x0
        (optionally) epsilon : Tensor, shape (bs, *dim) such that xt = mu_t + sigma_t * epsilon

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        x0, x1 = self.ot_sampler.sample_plan(x0, x1)
        return super().sample_location_and_conditional_flow(x0, x1, t, return_noise)

    def guided_sample_location_and_conditional_flow(
        self, x0, x1, y0=None, y1=None, t=None, return_noise=False
    ):
        r"""
        Compute the sample xt (drawn from N(t * x1 + (1 - t) * x0, sigma))
        and the conditional vector field ut(x1|x0) = x1 - x0, see Eq.(15) [1]
        with respect to the minibatch OT plan $\Pi$.

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        y0 : Tensor, shape (bs) (default: None)
            represents the source label minibatch
        y1 : Tensor, shape (bs) (default: None)
            represents the target label minibatch
        (optionally) t : Tensor, shape (bs)
            represents the time levels
            if None, drawn from uniform [0,1]
        return_noise : bool
            return the noise sample epsilon

        Returns
        -------
        t : FloatTensor, shape (bs)
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn from probability path pt
        ut : conditional vector field ut(x1|x0) = x1 - x0
        (optionally) epsilon : Tensor, shape (bs, *dim) such that xt = mu_t + sigma_t * epsilon

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        x0, x1, y0, y1 = self.ot_sampler.sample_plan_with_labels(x0, x1, y0, y1)
        if return_noise:
            t, xt, ut, eps = super().sample_location_and_conditional_flow(x0, x1, t, return_noise)
            return t, xt, ut, y0, y1, eps
        else:
            t, xt, ut = super().sample_location_and_conditional_flow(x0, x1, t, return_noise)
            return t, xt, ut, y0, y1


def projected_kinetic_cost_from_flat(
    x0_flat: torch.Tensor,
    v0_flat: torch.Tensor,
    x1_flat: torch.Tensor,
    T: float,
    cost_scale: Optional[Union[float, torch.Tensor]] = None,
    v0_mix: Optional[Union[float, torch.Tensor]] = None,
) -> torch.Tensor:
    r"""Compute a reduced 2nd-order kinetic-style OT cost matrix.

    This is the minimal closed-form base cost used in the user's v10 code after
    analytically eliminating the terminal velocity:

        cost = cost_scale * || x1 / T - (x0 / T + v0_mix * v0) ||^2.

    Parameters
    ----------
    x0_flat : Tensor, shape (bs, D)
        flattened source states
    v0_flat : Tensor, shape (bs, D)
        flattened source velocities
    x1_flat : Tensor, shape (bs, D)
        flattened target states
    T : float
        terminal time horizon
    cost_scale : float or Tensor, optional
        multiplicative cost scale (default: 3.0)
    v0_mix : float or Tensor, optional
        multiplier on v0 in the reduced cost (default: 1.0)

    Returns
    -------
    Tensor, shape (bs, bs)
        pairwise cost matrix
    """
    T = float(max(float(T), 1e-8))
    if v0_mix is None:
        v0_mix = x0_flat.new_tensor(1.0)
    elif not torch.is_tensor(v0_mix):
        v0_mix = x0_flat.new_tensor(float(v0_mix))

    if cost_scale is None:
        cost_scale = x0_flat.new_tensor(3.0)
    elif not torch.is_tensor(cost_scale):
        cost_scale = x0_flat.new_tensor(float(cost_scale))

    src = (x0_flat / T) + v0_flat * v0_mix
    tgt = x1_flat / T
    return (torch.cdist(src, tgt) ** 2) * cost_scale


def bridge_hermite_cubic(x0, v0, x1, v1, tau, T):
    r"""Construct a cubic Hermite bridge and its first/second derivatives.

    Parameters
    ----------
    x0, v0, x1, v1 : Tensor, shape (bs, *dim)
        endpoint positions and endpoint velocities
    tau : Tensor, shape (bs,)
        normalized time in [0, 1]
    T : float or Tensor
        terminal horizon

    Returns
    -------
    xt, vt, at : Tensor
        position, velocity and acceleration along the bridge
    """
    if torch.is_tensor(T):
        Tt = T.to(device=x0.device, dtype=x0.dtype)
        if Tt.dim() == 0:
            Tt = Tt.view(1)
        Tt = Tt.view(-1, *([1] * (x0.dim() - 1))).clamp_min(1e-8)
    else:
        Tt = x0.new_tensor(float(max(float(T), 1e-8))).view(1, *([1] * (x0.dim() - 1)))

    tau = tau.to(device=x0.device, dtype=x0.dtype).view(-1, *([1] * (x0.dim() - 1)))
    t2, t3 = tau * tau, tau * tau * tau

    xt = (
        (2 * t3 - 3 * t2 + 1) * x0
        + (t3 - 2 * t2 + tau) * (Tt * v0)
        + (-2 * t3 + 3 * t2) * x1
        + (t3 - t2) * (Tt * v1)
    )

    vt = (
        (6 * t2 - 6 * tau) * x0
        + (3 * t2 - 4 * tau + 1) * (Tt * v0)
        + (-6 * t2 + 6 * tau) * x1
        + (3 * t2 - 2 * tau) * (Tt * v1)
    ) / Tt

    at = (
        (12 * tau - 6) * x0
        + (6 * tau - 4) * (Tt * v0)
        + (-12 * tau + 6) * x1
        + (6 * tau - 2) * (Tt * v1)
    ) / (Tt * Tt)

    return xt, vt, at


class SecondOrderConditionalFlowMatcher(ConditionalFlowMatcher):
    r"""Minimal 2nd-order CFM matcher aligned with TorchCFM's API style.

    This matcher returns an augmented state and augmented vector-field target:
        z_t = [x_t, v_t]
        u_t = [v_t, a_t]
    where (x_t, v_t, a_t) are generated from a cubic Hermite bridge.
    """

    def __init__(
        self,
        sigma: Union[float, int] = 0.0,
        sigma_v0: Union[float, int] = 1.0,
        T: Union[float, int] = 1.0,
        v1_p_coef: Union[float, int] = 1.5,
        v1_q_coef: Union[float, int] = -0.5,
    ):
        super().__init__(sigma=sigma)
        self.sigma_v0 = float(sigma_v0)
        self.T = float(T)
        self.v1_p_coef = float(v1_p_coef)
        self.v1_q_coef = float(v1_q_coef)

    def sample_v0_like(self, x0):
        return self.sigma_v0 * torch.randn_like(x0)

    def compute_terminal_velocity(self, x0, v0, x1):
        T = max(self.T, 1e-8)
        delta_x = (x1 - x0) / T
        return self.v1_p_coef * delta_x + self.v1_q_coef * v0

    def sample_location_and_conditional_flow(
        self, x0, x1, t=None, return_noise=False, return_aux=False
    ):
        r"""Sample a 2nd-order bridge and corresponding augmented flow target.

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            source minibatch (initial positions)
        x1 : Tensor, shape (bs, *dim)
            target minibatch (terminal positions)
        t : Tensor, shape (bs,), optional
            normalized times in [0, 1]. If None, sampled uniformly.
        return_noise : bool
            kept for API compatibility with TorchCFM. The 2nd-order minimal bridge
            implemented here is deterministic, so the returned noise is zeros.
        return_aux : bool
            if True, also returns a dict with x/v/a endpoint/intermediate tensors.

        Returns
        -------
        t : FloatTensor, shape (bs,)
        zt : Tensor, shape (bs, 2*C, ...)
            augmented state [x_t, v_t]
        ut : Tensor, shape (bs, 2*C, ...)
            augmented target vector field [v_t, a_t]
        (optionally) eps : Tensor
            zeros-like zt (compatibility placeholder)
        (optionally) aux : dict
            contains x0, x1, v0, v1, xt, vt, at
        """
        if t is None:
            t = torch.rand(x0.shape[0]).type_as(x0)
        assert len(t) == x0.shape[0], "t has to have batch size dimension"

        if self.sigma != 0:
            warnings.warn(
                "SecondOrderConditionalFlowMatcher currently ignores `sigma` and uses a deterministic bridge."
            )

        v0 = self.sample_v0_like(x0)
        v1 = self.compute_terminal_velocity(x0, v0, x1)
        xt, vt, at = bridge_hermite_cubic(x0, v0, x1, v1, t, self.T)

        zt = torch.cat([xt, vt], dim=1)
        ut = torch.cat([vt, at], dim=1)

        aux = {
            "x0": x0,
            "x1": x1,
            "v0": v0,
            "v1": v1,
            "xt": xt,
            "vt": vt,
            "at": at,
        }

        if return_noise:
            eps = torch.zeros_like(zt)
            if return_aux:
                return t, zt, ut, eps, aux
            return t, zt, ut, eps
        else:
            if return_aux:
                return t, zt, ut, aux
            return t, zt, ut


class ExactOptimalTransportSecondOrderConditionalFlowMatcher(SecondOrderConditionalFlowMatcher):
    r"""2nd-order OT-CFM matcher with custom kinetic-style minibatch OT cost.

    The API mirrors :class:`ExactOptimalTransportConditionalFlowMatcher`, but the
    sampled state/target are augmented 2nd-order tensors:
        z_t = [x_t, v_t], u_t = [v_t, a_t].

    The OT pairing uses a reduced kinetic-style cost matrix built from (x0, v0, x1).
    """

    def __init__(
        self,
        sigma: Union[float, int] = 0.0,
        sigma_v0: Union[float, int] = 1.0,
        T: Union[float, int] = 1.0,
        v1_p_coef: Union[float, int] = 1.5,
        v1_q_coef: Union[float, int] = -0.5,
        cost_scale: Union[float, int] = 3.0,
        cost_v0_mix: Union[float, int] = 1.0,
        ot_method: str = "exact",
        ot_reg: float = 0.05,
        ot_reg_m: float = 1.0,
        normalize_cost: bool = False,
        num_threads: Union[int, str] = 1,
        warn: bool = True,
        replace: bool = True,
    ):
        super().__init__(
            sigma=sigma,
            sigma_v0=sigma_v0,
            T=T,
            v1_p_coef=v1_p_coef,
            v1_q_coef=v1_q_coef,
        )
        self.cost_scale = float(cost_scale)
        self.cost_v0_mix = float(cost_v0_mix)
        self.replace = replace
        self.ot_sampler = OTPlanSampler(
            method=ot_method,
            reg=ot_reg,
            reg_m=ot_reg_m,
            normalize_cost=normalize_cost,
            num_threads=num_threads,
            warn=warn,
        )

    def compute_ot_cost(self, x0, v0, x1):
        x0_flat = x0.reshape(x0.shape[0], -1) if x0.dim() > 2 else x0
        v0_flat = v0.reshape(v0.shape[0], -1) if v0.dim() > 2 else v0
        x1_flat = x1.reshape(x1.shape[0], -1) if x1.dim() > 2 else x1
        return projected_kinetic_cost_from_flat(
            x0_flat,
            v0_flat,
            x1_flat,
            T=self.T,
            cost_scale=self.cost_scale,
            v0_mix=self.cost_v0_mix,
        )

    def sample_location_and_conditional_flow(
        self, x0, x1, t=None, return_noise=False, return_aux=False
    ):
        r"""Sample 2nd-order augmented targets after minibatch OT pairing."""
        if t is None:
            t = torch.rand(x0.shape[0]).type_as(x0)
        assert len(t) == x0.shape[0], "t has to have batch size dimension"

        if self.sigma != 0:
            warnings.warn(
                "ExactOptimalTransportSecondOrderConditionalFlowMatcher currently ignores `sigma` "
                "and uses a deterministic bridge."
            )

        v0 = self.sample_v0_like(x0)
        cost = self.compute_ot_cost(x0, v0, x1)
        x0m, x1m, i, j = self.ot_sampler.sample_plan_from_cost(
            x0, x1, cost, replace=self.replace, return_indices=True
        )
        v0m = v0[i]

        v1m = self.compute_terminal_velocity(x0m, v0m, x1m)
        xt, vt, at = bridge_hermite_cubic(x0m, v0m, x1m, v1m, t, self.T)

        zt = torch.cat([xt, vt], dim=1)
        ut = torch.cat([vt, at], dim=1)

        aux = {
            "x0": x0m,
            "x1": x1m,
            "v0": v0m,
            "v1": v1m,
            "xt": xt,
            "vt": vt,
            "at": at,
            "pair_i": i,
            "pair_j": j,
            "cost": cost,
        }

        if return_noise:
            eps = torch.zeros_like(zt)
            if return_aux:
                return t, zt, ut, eps, aux
            return t, zt, ut, eps
        else:
            if return_aux:
                return t, zt, ut, aux
            return t, zt, ut



class TargetConditionalFlowMatcher(ConditionalFlowMatcher):
    """Lipman et al.

    2023 style target OT conditional flow matching. This class inherits the ConditionalFlowMatcher
    and override the compute_mu_t, compute_sigma_t and compute_conditional_flow functions in order
    to compute [2]'s flow matching.

    [2] Flow Matching for Generative Modelling, ICLR, Lipman et al.
    """

    def compute_mu_t(self, x0, x1, t):
        """Compute the mean of the probability path tx1, see (Eq.20) [2].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t : FloatTensor, shape (bs)

        Returns
        -------
        mean mu_t: t * x1

        References
        ----------
        [2] Flow Matching for Generative Modelling, ICLR, Lipman et al.
        """
        del x0
        t = pad_t_like_x(t, x1)
        return t * x1

    def compute_sigma_t(self, t):
        """
        Compute the standard deviation of the probability path N(t x1, 1 - (1 - sigma) t), see (Eq.20) [2].

        Parameters
        ----------
        t : FloatTensor, shape (bs)

        Returns
        -------
        standard deviation sigma 1 - (1 - sigma) t

        References
        ----------
        [2] Flow Matching for Generative Modelling, ICLR, Lipman et al.
        """
        return 1 - (1 - self.sigma) * t

    def compute_conditional_flow(self, x0, x1, t, xt):
        """
        Compute the conditional vector field ut(x1|x0) = (x1 - (1 - sigma) t)/(1 - (1 - sigma)t), see Eq.(21) [2].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t : FloatTensor, shape (bs)
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn from probability path pt

        Returns
        -------
        ut : conditional vector field ut(x1|x0) = (x1 - (1 - sigma) t)/(1 - (1 - sigma)t)

        References
        ----------
        [1] Flow Matching for Generative Modelling, ICLR, Lipman et al.
        """
        del x0
        t = pad_t_like_x(t, x1)
        return (x1 - (1 - self.sigma) * xt) / (1 - (1 - self.sigma) * t)


class SchrodingerBridgeConditionalFlowMatcher(ConditionalFlowMatcher):
    """Child class for Schrödinger bridge conditional flow matching method.

    This class implements the SB-CFM methods from [1] and inherits the ConditionalFlowMatcher
    parent class.

    It overrides the compute_sigma_t, compute_conditional_flow and
    sample_location_and_conditional_flow functions.
    """

    def __init__(self, sigma: Union[float, int] = 1.0, ot_method="exact"):
        r"""Initialize the SchrodingerBridgeConditionalFlowMatcher class.

        It requires the hyper- parameter $\sigma$ and the entropic OT map.

        Parameters
        ----------
        sigma : Union[float, int]
        ot_sampler: exact OT method to draw couplings (x0, x1) (see Eq.(17) [1]).
            we use exact as the default as we found this to perform better
            (more accurate and faster) in practice for reasonable batch sizes.
            We note that as batchsize --> infinity the correct choice is the
            sinkhorn method theoretically.
        """
        if sigma <= 0:
            raise ValueError(f"Sigma must be strictly positive, got {sigma}.")
        elif sigma < 1e-3:
            warnings.warn("Small sigma values may lead to numerical instability.")
        super().__init__(sigma)
        self.ot_method = ot_method
        self.ot_sampler = OTPlanSampler(method=ot_method, reg=2 * self.sigma**2)

    def compute_sigma_t(self, t):
        """
        Compute the standard deviation of the probability path N(t * x1 + (1 - t) * x0, sqrt(t * (1 - t))*sigma^2),
        see (Eq.20) [1].

        Parameters
        ----------
        t : FloatTensor, shape (bs)

        Returns
        -------
        standard deviation sigma

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        return self.sigma * torch.sqrt(t * (1 - t))

    def compute_conditional_flow(self, x0, x1, t, xt):
        """Compute the conditional vector field.

        ut(x1|x0) = (1 - 2 * t) / (2 * t * (1 - t)) * (xt - mu_t) + x1 - x0,
        see Eq.(21) [1].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t : FloatTensor, shape (bs)
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn from probability path pt

        Returns
        -------
        ut : conditional vector field
        ut(x1|x0) = (1 - 2 * t) / (2 * t * (1 - t)) * (xt - mu_t) + x1 - x0

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models
        with minibatch optimal transport, Preprint, Tong et al.
        """
        t = pad_t_like_x(t, x0)
        mu_t = self.compute_mu_t(x0, x1, t)
        sigma_t_prime_over_sigma_t = (1 - 2 * t) / (2 * t * (1 - t) + 1e-8)
        ut = sigma_t_prime_over_sigma_t * (xt - mu_t) + x1 - x0
        return ut

    def sample_location_and_conditional_flow(self, x0, x1, t=None, return_noise=False):
        """
        Compute the sample xt (drawn from N(t * x1 + (1 - t) * x0, sqrt(t * (1 - t))*sigma^2 ))
        and the conditional vector field ut(x1|x0) = (1 - 2 * t) / (2 * t * (1 - t)) * (xt - mu_t) + x1 - x0,
        (see Eq.(15) [1]) with respect to the minibatch entropic OT plan.

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        (optionally) t : Tensor, shape (bs)
            represents the time levels
            if None, drawn from uniform [0,1]
        return_noise: bool
            return the noise sample epsilon


        Returns
        -------
        t : FloatTensor, shape (bs)
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn from probability path pt
        ut : conditional vector field ut(x1|x0) = x1 - x0
        (optionally) epsilon : Tensor, shape (bs, *dim) such that xt = mu_t + sigma_t * epsilon

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        x0, x1 = self.ot_sampler.sample_plan(x0, x1)
        return super().sample_location_and_conditional_flow(x0, x1, t, return_noise)

    def guided_sample_location_and_conditional_flow(
        self, x0, x1, y0=None, y1=None, t=None, return_noise=False
    ):
        r"""
        Compute the sample xt (drawn from N(t * x1 + (1 - t) * x0, sigma))
        and the conditional vector field ut(x1|x0) = x1 - x0, see Eq.(15) [1]
        with respect to the minibatch entropic OT plan $\Pi$.

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        y0 : Tensor, shape (bs) (default: None)
            represents the source label minibatch
        y1 : Tensor, shape (bs) (default: None)
            represents the target label minibatch
        (optionally) t : Tensor, shape (bs)
            represents the time levels
            if None, drawn from uniform [0,1]
        return_noise : bool
            return the noise sample epsilon

        Returns
        -------
        t : FloatTensor, shape (bs)
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn from probability path pt
        ut : conditional vector field ut(x1|x0) = x1 - x0
        (optionally) epsilon : Tensor, shape (bs, *dim) such that xt = mu_t + sigma_t * epsilon

        References
        ----------
        [1] Improving and Generalizing Flow-Based Generative Models with minibatch optimal transport, Preprint, Tong et al.
        """
        x0, x1, y0, y1 = self.ot_sampler.sample_plan_with_labels(x0, x1, y0, y1)
        if return_noise:
            t, xt, ut, eps = super().sample_location_and_conditional_flow(x0, x1, t, return_noise)
            return t, xt, ut, y0, y1, eps
        else:
            t, xt, ut = super().sample_location_and_conditional_flow(x0, x1, t, return_noise)
            return t, xt, ut, y0, y1


class VariancePreservingConditionalFlowMatcher(ConditionalFlowMatcher):
    """Albergo et al.

    2023 trigonometric interpolants class. This class inherits the ConditionalFlowMatcher and
    override the compute_mu_t and compute_conditional_flow functions in order to compute [3]'s
    trigonometric interpolants.

    [3] Stochastic Interpolants: A Unifying Framework for Flows and Diffusions, Albergo et al.
    """

    def compute_mu_t(self, x0, x1, t):
        r"""Compute the mean of the probability path (Eq.5) from [3].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t : FloatTensor, shape (bs)

        Returns
        -------
        mean mu_t: cos(pi t/2)x0 + sin(pi t/2)x1

        References
        ----------
        [3] Stochastic Interpolants: A Unifying Framework for Flows and Diffusions, Albergo et al.
        """
        t = pad_t_like_x(t, x0)
        return torch.cos(math.pi / 2 * t) * x0 + torch.sin(math.pi / 2 * t) * x1

    def compute_conditional_flow(self, x0, x1, t, xt):
        r"""Compute the conditional vector field similar to [3].

        ut(x1|x0) = pi/2 (cos(pi*t/2) x1 - sin(pi*t/2) x0),
        see Eq.(21) [3].

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t : FloatTensor, shape (bs)
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn from probability path pt

        Returns
        -------
        ut : conditional vector field
        ut(x1|x0) = pi/2 (cos(pi*t/2) x1 - sin(\pi*t/2) x0)

        References
        ----------
        [3] Stochastic Interpolants: A Unifying Framework for Flows and Diffusions, Albergo et al.
        """
        del xt
        t = pad_t_like_x(t, x0)
        return math.pi / 2 * (torch.cos(math.pi / 2 * t) * x1 - torch.sin(math.pi / 2 * t) * x0)
