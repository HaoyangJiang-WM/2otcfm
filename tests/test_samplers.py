import torch

from vtvfm.samplers import heun_sample, taylor2_sample, verlet_sample


class ConstantAcceleration:
    def __init__(self, value: float) -> None:
        self.value = value
        self.nfe = 0

    def __call__(self, x: torch.Tensor, v: torch.Tensor, tau) -> torch.Tensor:
        del v, tau
        self.nfe += 1
        return torch.full_like(x, self.value)


def test_second_order_solvers_integrate_constant_acceleration() -> None:
    x0 = torch.tensor([[1.0, -2.0]])
    v0 = torch.tensor([[0.5, 1.5]])
    horizon = 1.2
    acceleration = 0.75
    expected_x = x0 + horizon * v0 + 0.5 * horizon**2 * acceleration
    expected_v = v0 + horizon * acceleration

    for solver in (heun_sample, taylor2_sample, verlet_sample):
        field = ConstantAcceleration(acceleration)
        x_t, v_t = solver(field, x0.clone(), v0.clone(), steps=6, T=horizon)
        torch.testing.assert_close(x_t, expected_x, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(v_t, expected_v, atol=1e-6, rtol=1e-6)
