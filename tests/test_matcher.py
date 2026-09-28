import torch

from vtvfm.matcher import (
    bridge_hermite_cubic,
    full_boundary_cost_matrix,
    projected_cost_matrix,
    terminal_velocity_closure,
)


def test_variational_closure_satisfies_free_terminal_acceleration() -> None:
    torch.manual_seed(0)
    x0 = torch.randn(4, 3)
    v0 = torch.randn(4, 3)
    x1 = torch.randn(4, 3)
    horizon = 1.7

    v1 = terminal_velocity_closure(x0, v0, x1, horizon)
    x_t, v_t, a_t = bridge_hermite_cubic(
        x0, v0, x1, v1, torch.ones(x0.shape[0]), horizon
    )

    torch.testing.assert_close(x_t, x1)
    torch.testing.assert_close(v_t, v1)
    torch.testing.assert_close(a_t, torch.zeros_like(a_t), atol=1e-6, rtol=1e-6)


def test_bridge_matches_both_endpoint_states() -> None:
    torch.manual_seed(1)
    x0, v0, x1, v1 = (torch.randn(5, 2) for _ in range(4))

    start = bridge_hermite_cubic(x0, v0, x1, v1, torch.zeros(5), 2.0)
    end = bridge_hermite_cubic(x0, v0, x1, v1, torch.ones(5), 2.0)

    torch.testing.assert_close(start[0], x0)
    torch.testing.assert_close(start[1], v0)
    torch.testing.assert_close(end[0], x1)
    torch.testing.assert_close(end[1], v1)


def test_projected_cost_is_squared_distance_from_ballistic_prediction() -> None:
    x0 = torch.tensor([[0.0, 1.0], [2.0, -1.0]])
    v0 = torch.tensor([[1.0, 0.0], [-1.0, 2.0]])
    x1 = torch.tensor([[2.0, 1.0], [0.0, 3.0]])
    horizon = 2.0

    expected = (3.0 / horizon**3) * torch.cdist(x0 + horizon * v0, x1).square()
    torch.testing.assert_close(projected_cost_matrix(x0, v0, x1, horizon), expected)


def test_full_boundary_cost_is_zero_for_constant_velocity_paths() -> None:
    x0 = torch.tensor([[0.0, 1.0], [2.0, -1.0]])
    v0 = torch.tensor([[1.0, 0.5], [-0.5, 2.0]])
    horizon = 1.5
    x1 = x0 + horizon * v0
    cost = full_boundary_cost_matrix(x0, v0, x1, v0, horizon)

    torch.testing.assert_close(cost.diag(), torch.zeros(2), atol=2e-5, rtol=1e-5)
