"""Mini-batch OT plan computation and pair sampling (Appendix E.3).

Adapted from TorchCFM (https://github.com/atong01/conditional-flow-matching, MIT License).
"""

import warnings
from functools import partial

import numpy as np
import ot as pot
import torch


class OTPlanSampler:
    """Computes a mini-batch OT plan from a precomputed cost matrix and samples
    matched pairs (i, j) ~ P* from it."""

    def __init__(
        self,
        method: str = "sinkhorn",
        reg: float = 0.05,
        normalize_cost: bool = True,
        num_threads=1,
        warn: bool = True,
    ) -> None:
        """
        Parameters
        ----------
        method : "sinkhorn" (entropic OT, used in the paper) or "exact" (network simplex).
        reg : entropic regularization epsilon for Sinkhorn.
        normalize_cost : divide the cost matrix by its maximum before solving, so that
            `reg` is relative to the largest pairwise cost. Keeps Sinkhorn numerically
            stable for high-dimensional data such as images.
        num_threads : threads for the exact solver.
        warn : warn when the plan is numerically degenerate.
        """
        if method == "sinkhorn":
            self.ot_fn = partial(pot.sinkhorn, reg=reg)
        elif method == "exact":
            self.ot_fn = partial(pot.emd, numThreads=num_threads)
        else:
            raise ValueError(f"Unknown OT method: {method}")
        self.method = method
        self.reg = reg
        self.normalize_cost = normalize_cost
        self.warn = warn

    def get_map_from_cost(self, M: torch.Tensor) -> np.ndarray:
        """Solve OT with uniform marginals a_i = 1/m, b_j = 1/n for cost matrix M (m x n)."""
        if M.dim() != 2:
            raise ValueError(f"M must be 2D, got shape {tuple(M.shape)}")
        a, b = pot.unif(M.shape[0]), pot.unif(M.shape[1])
        M_work = M.detach().double()
        if self.normalize_cost:
            M_work = M_work / M_work.max().clamp_min(1e-12)

        p = self.ot_fn(a, b, M_work.cpu().numpy())
        if not np.all(np.isfinite(p)) or np.abs(p.sum()) < 1e-8:
            if self.warn:
                warnings.warn("Numerical errors in OT plan, reverting to uniform plan.")
            p = np.ones((M.shape[0], M.shape[1])) / (M.shape[0] * M.shape[1])
        return p

    @staticmethod
    def sample_map(pi: np.ndarray, batch_size: int, replace: bool = True):
        """Sample index pairs (i, j) jointly from the plan pi."""
        p = pi.flatten()
        p = p / p.sum()
        choices = np.random.choice(pi.shape[0] * pi.shape[1], p=p, size=batch_size, replace=replace)
        return np.divmod(choices, pi.shape[1])

    def sample_pairs_from_cost(self, M: torch.Tensor, batch_size: int, replace: bool = True):
        """Return index tensors (i, j) of matched pairs drawn from the OT plan of M."""
        pi = self.get_map_from_cost(M)
        i, j = self.sample_map(pi, batch_size, replace=replace)
        device = M.device
        return (torch.as_tensor(i, device=device, dtype=torch.long),
                torch.as_tensor(j, device=device, dtype=torch.long))
