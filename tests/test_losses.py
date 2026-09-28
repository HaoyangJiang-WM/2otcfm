import torch

from vtvfm.losses import acceleration_divergence_loss, local_consistency_losses


def test_local_consistency_is_zero_for_constant_acceleration_step() -> None:
    torch.manual_seed(2)
    x_t = torch.randn(4, 3)
    v_t = torch.randn(4, 3)
    acceleration = torch.randn(4, 3)
    dt = torch.full((4, 1), 0.1)
    v_next = v_t + dt * acceleration
    x_next = x_t + dt * v_t + 0.5 * dt.square() * acceleration

    loss_va, loss_xv = local_consistency_losses(
        x_t, v_t, acceleration, x_next, v_next, dt
    )

    torch.testing.assert_close(loss_va, torch.tensor(0.0))
    torch.testing.assert_close(loss_xv, torch.tensor(0.0))


def test_adm_matches_latent_velocity_divergence_target() -> None:
    batch, dimension, horizon = 3, 5, 2.0
    tau = torch.tensor([0.1, 0.4, 0.8])
    state = torch.randn(batch, 2 * dimension, requires_grad=True)
    remaining_time = ((1.0 - tau) * horizon).unsqueeze(1)
    acceleration = -3.0 * state[:, dimension:] / remaining_time

    loss = acceleration_divergence_loss(
        acceleration,
        state,
        tau,
        position_channels=dimension,
        horizon=horizon,
        num_probes=1,
        probe="rademacher",
        target=-3.0,
    )

    torch.testing.assert_close(loss, torch.tensor(0.0), atol=1e-6, rtol=1e-6)
