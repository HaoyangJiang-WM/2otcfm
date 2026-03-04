# Inspired from https://github.com/w86763777/pytorch-ddpm/tree/master.
# Authors: Kilian Fatras / Alexander Tong / Modified for minimal 2nd-order CFM (TorchCFM-aligned)
# Scheme B (true 3-channel output): predict acceleration only (a), while preserving auxiliary consistency losses

import copy
import os

import torch
import torch.nn as nn
from absl import app, flags
from torchdyn.core import NeuralODE
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import trange

from utils_cifar import ema, infiniteloop
from torchcfm.conditional_flow_matching import (
    ExactOptimalTransportSecondOrderConditionalFlowMatcher,
    SecondOrderConditionalFlowMatcher,
    bridge_hermite_cubic,
)
from torchcfm.models.unet.unet import UNetModelWrapper


FLAGS = flags.FLAGS

# Matcher / training mode
flags.DEFINE_string("model", "otcfm2_accel3", help="2nd-order flow matching model type: ['otcfm2_accel3', 'icfm2_accel3']")
flags.DEFINE_string("output_dir", "./results/", help="output_directory")

# 2nd-order matcher hyperparameters (minimal version)
flags.DEFINE_float("sigma_v0", 1.0, help="std of initial velocity v0 ~ N(0, sigma_v0^2 I)")
flags.DEFINE_float("horizon_T", 1.0, help="terminal horizon T for the 2nd-order bridge")
flags.DEFINE_float("v1_p_coef", 1.5, help="terminal velocity closure coefficient p")
flags.DEFINE_float("v1_q_coef", -0.5, help="terminal velocity closure coefficient q")

# OT hyperparameters (minimal kinetic-style cost)
flags.DEFINE_string("ot_method", "exact", help="OT solver method: ['exact', 'sinkhorn', 'unbalanced', 'partial']")
flags.DEFINE_float("ot_reg", 0.05, help="regularization for sinkhorn/unbalanced/partial OT")
flags.DEFINE_float("ot_reg_m", 1.0, help="mass regularization for unbalanced OT")
flags.DEFINE_float("ot_cost_scale", 3.0, help="scale for reduced kinetic OT cost")
flags.DEFINE_float("ot_cost_v0_mix", 1.0, help="mix coefficient on v0 in reduced kinetic OT cost")
flags.DEFINE_bool("ot_normalize_cost", False, help="normalize OT cost matrix")
flags.DEFINE_bool("ot_replace", True, help="sample OT pair indices with replacement")

# UNet flags
flags.DEFINE_integer("num_channel", 128, help="base channel of UNet")

flags.DEFINE_integer("num_res_blocks", 2, help="number of residual blocks per resolution level")
flags.DEFINE_string("channel_mult", "1,2,2,2", help="channel multipliers, comma-separated (e.g., '1,2,2,2' or '1,2,3,4')")
flags.DEFINE_string("attention_resolutions", "16", help="attention resolutions string passed to UNetModelWrapper")
flags.DEFINE_integer("num_heads", 4, help="number of attention heads")
flags.DEFINE_integer("num_head_channels", 64, help="channels per attention head")
flags.DEFINE_float("dropout", 0.1, help="UNet dropout")

# Training flags
flags.DEFINE_float("lr", 2e-4, help="target learning rate")
flags.DEFINE_float("grad_clip", 1.0, help="gradient norm clipping")
flags.DEFINE_integer("total_steps", 400001, help="total training steps")
flags.DEFINE_integer("warmup", 5000, help="learning rate warmup")
flags.DEFINE_integer("batch_size", 128, help="batch size")
flags.DEFINE_integer("num_workers", 4, help="workers of Dataloader")
flags.DEFINE_float("ema_decay", 0.9999, help="ema decay rate")
flags.DEFINE_bool("parallel", False, help="multi gpu training")

# Loss weights (Scheme B: predict acceleration only)
flags.DEFINE_float("loss_a_weight", 1.0, help="weight for acceleration-target loss")

# Auxiliary consistency losses (all optional)
flags.DEFINE_float("short_rollout_weight", 0.0, help="weight for short-rollout dynamic consistency")
flags.DEFINE_float("short_rollout_v_weight", 1.0, help="velocity term weight inside short-rollout loss")
flags.DEFINE_integer("short_rollout_steps", 2, help="Euler substeps in differentiable short rollout")

flags.DEFINE_float("taylor2_weight", 0.0, help="weight for Taylor2 position consistency")
flags.DEFINE_float("va_int_weight", 0.0, help="weight for trapezoidal velocity-from-acceleration consistency")
flags.DEFINE_float("xv_int_weight", 0.0, help="weight for x-from-a double-integral consistency")

# Shared schedule / dtau sampling for auxiliary losses
flags.DEFINE_integer("aux_cons_start_step", 0, help="step to start auxiliary consistency losses")
flags.DEFINE_integer("aux_cons_warmup_steps", 0, help="warmup for auxiliary consistency weights")
flags.DEFINE_float("aux_cons_dtau_min", 0.02, help="min normalized dtau for auxiliary consistency")
flags.DEFINE_float("aux_cons_dtau_max", 0.08, help="max normalized dtau for auxiliary consistency")

# Evaluation / sampling
flags.DEFINE_integer(
    "save_step",
    20000,
    help="frequency of saving checkpoints, 0 to disable during training",
)
flags.DEFINE_integer("sample_steps", 100, help="number of time grid points for Verlet-style sample generation")
flags.DEFINE_integer("num_sample_images", 64, help="number of images to sample for sanity check")

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if use_cuda else "cpu")



def warmup_lr(step: int):
    """Linear LR warmup to 1.0 over FLAGS.warmup steps."""
    w = int(max(getattr(FLAGS, "warmup", 0), 0))
    if w <= 0:
        return 1.0
    return min(1.0, float(step + 1) / float(w))


def _linear_warm(step, start_step, warmup_steps, v0=0.0, v1=1.0):
    if step < start_step:
        return v0
    if warmup_steps <= 0:
        return v1
    alpha = min(1.0, float(step - start_step) / float(max(warmup_steps, 1)))
    return v0 + (v1 - v0) * alpha


def _sample_augmented_z0(batch_size, img_shape=(3, 32, 32), sigma_v0=1.0, device=None, dtype=torch.float32):
    """Sample initial augmented state z0=[x0,v0] for generation."""
    if device is None:
        device = torch.device("cpu")
    x0 = torch.randn((batch_size, *img_shape), device=device, dtype=dtype)
    v0 = float(sigma_v0) * torch.randn_like(x0)
    return torch.cat([x0, v0], dim=1)


def short_rollout_euler_augmented_accel(model_a, z_start, tau_start, dtau, steps, horizon_T, c=3):
    """
    Differentiable short rollout on z=[x,v] using accel-only model_a(tau, z)->a.
    Integrates over normalized tau with dt_real = dtau * T.
    """
    B = z_start.shape[0]
    steps = max(int(steps), 1)
    z = z_start
    tau_cur = tau_start
    h_tau = dtau / float(steps)

    for _ in range(steps):
        x = z[:, :c]
        v = z[:, c:2*c]
        a = model_a(tau_cur, z)
        h_real = (h_tau * float(horizon_T)).view(B, 1, 1, 1)
        x = x + h_real * v
        v = v + h_real * a
        z = torch.cat([x, v], dim=1)
        tau_cur = (tau_cur + h_tau).clamp(max=1.0)
    return z



def _parse_channel_mult(s: str):
    if isinstance(s, (list, tuple)):
        return list(s)
    s = str(s).strip()
    if not s:
        return [1, 2, 2, 2]
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def _replace_unet_output_channels(unet, out_channels: int):
    """Replace final conv head so the UNet directly outputs `out_channels` (zero-init like guided-diffusion)."""
    if not hasattr(unet, "out") or len(unet.out) < 1:
        raise ValueError("Unexpected UNetModelWrapper structure: missing .out sequential head")
    old_conv = unet.out[-1]
    if not isinstance(old_conv, nn.Conv2d):
        raise ValueError(f"Expected final layer to be nn.Conv2d, got {type(old_conv)}")
    new_conv = nn.Conv2d(
        in_channels=old_conv.in_channels,
        out_channels=out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        dilation=old_conv.dilation,
        groups=old_conv.groups,
        bias=(old_conv.bias is not None),
        padding_mode=old_conv.padding_mode,
    ).to(old_conv.weight.device, dtype=old_conv.weight.dtype)
    nn.init.zeros_(new_conv.weight)
    if new_conv.bias is not None:
        nn.init.zeros_(new_conv.bias)
    unet.out[-1] = new_conv
    return unet



class AugmentedSecondOrderVectorField(nn.Module):
    """
    Legacy torchdyn vector field wrapper (kept for reference).
    For Scheme B sampling we now use an explicit velocity-Verlet-style integrator
    to enforce dx/dt = v and avoid torchdyn time-signature issues.
    """

    def __init__(self, accel_model, c=3):
        super().__init__()
        self.accel_model = accel_model
        self.c = c

    def forward(self, t, z, args=None):
        B = z.shape[0]
        if not torch.is_tensor(t):
            t = torch.tensor(t, device=z.device, dtype=z.dtype)
        t = t.to(device=z.device, dtype=z.dtype)
        if t.ndim == 0:
            t_batch = t.expand(B)
        elif t.ndim == 1 and t.shape[0] == B:
            t_batch = t
        elif t.numel() == 1:
            t_batch = t.reshape(()).expand(B)
        else:
            t_batch = t.reshape(-1)[0].expand(B)

        v = z[:, self.c : 2 * self.c]
        a = self.accel_model(t_batch, z)
        return torch.cat([v, a], dim=1)


def _sample_steps_to_t_grid(sample_steps: int, device):
    # Keep semantics aligned with the earlier NeuralODE version:
    # t_span had `sample_steps` points => `sample_steps-1` intervals.
    n_pts = max(int(sample_steps), 2)
    return torch.linspace(0.0, 1.0, n_pts, device=device)


def _velocity_verlet_rollout_accel(model_a, z0, t_grid, horizon_T, c=3):
    """
    Velocity-Verlet-style rollout for Scheme B (acceleration-only model).

    State: z = [x, v]
    Dynamics (real time): dx/dt = v, dv/dt = a_theta(tau, z), where tau in [0,1].

    We integrate over normalized tau using dt_real = (tau_{k+1} - tau_k) * T.
    Because a_theta depends on (x, v, tau), this is a kick-drift-kick style integrator
    (not guaranteed symplectic in the strict Hamiltonian sense when a depends on v/t),
    but it preserves the kinematic constraint x' = v by construction.
    """
    if t_grid.ndim != 1 or t_grid.numel() < 2:
        raise ValueError(f"Expected 1D t_grid with at least 2 points, got {tuple(t_grid.shape)}")

    B = z0.shape[0]
    z = z0
    for k in range(t_grid.numel() - 1):
        tau_k = t_grid[k]
        tau_k1 = t_grid[k + 1]
        h_tau = (tau_k1 - tau_k).to(device=z.device, dtype=z.dtype)
        h_real = (h_tau * float(horizon_T)).reshape(1, 1, 1, 1)

        x = z[:, :c]
        v = z[:, c : 2 * c]

        tau_batch_k = tau_k.to(device=z.device, dtype=z.dtype).expand(B)
        a_k = model_a(tau_batch_k, z)

        # Kick (half)
        v_half = v + 0.5 * h_real * a_k
        # Drift
        x_next = x + h_real * v_half

        # Evaluate acceleration at next time using provisional state [x_next, v_half]
        tau_batch_k1 = tau_k1.to(device=z.device, dtype=z.dtype).expand(B)
        z_prov = torch.cat([x_next, v_half], dim=1)
        a_k1 = model_a(tau_batch_k1, z_prov)

        # Kick (half)
        v_next = v_half + 0.5 * h_real * a_k1
        z = torch.cat([x_next, v_next], dim=1)

    return z


def generate_samples_2nd_schemeB(
    accel_model,
    parallel,
    savedir,
    step,
    sigma_v0=1.0,
    sample_steps=100,
    num_images=64,
    net_="normal",
):
    """
    Save generated images for 2nd-order CNF with augmented state z=[x,v]
    using accel-only model (true 3-channel output), sampled with a velocity-Verlet-style integrator.
    """
    accel_model.eval()
    model_ = copy.deepcopy(accel_model)
    if parallel:
        model_ = model_.module.to(device)

    with torch.no_grad():
        z0 = _sample_augmented_z0(
            batch_size=num_images,
            img_shape=(3, 32, 32),
            sigma_v0=sigma_v0,
            device=device,
        )
        t_grid = _sample_steps_to_t_grid(sample_steps, device=device)
        zT = _velocity_verlet_rollout_accel(
            model_a=model_,
            z0=z0,
            t_grid=t_grid,
            horizon_T=FLAGS.horizon_T,
            c=3,
        )
        xT = zT[:, :3].view([-1, 3, 32, 32]).clip(-1, 1)
        xT = xT / 2 + 0.5
        save_image(xT, os.path.join(savedir, f"{net_}_generated_2CFM_images_step_{step}.png"), nrow=8)

    accel_model.train()


def build_matcher():

    sigma = 0.0  # deterministic 2nd-order bridge in this implementation
    if FLAGS.model in ["otcfm2_accel3", "otcfm2"]:
        return ExactOptimalTransportSecondOrderConditionalFlowMatcher(
            sigma=sigma,
            sigma_v0=FLAGS.sigma_v0,
            T=FLAGS.horizon_T,
            v1_p_coef=FLAGS.v1_p_coef,
            v1_q_coef=FLAGS.v1_q_coef,
            cost_scale=FLAGS.ot_cost_scale,
            cost_v0_mix=FLAGS.ot_cost_v0_mix,
            ot_method=FLAGS.ot_method,
            ot_reg=FLAGS.ot_reg,
            ot_reg_m=FLAGS.ot_reg_m,
            normalize_cost=FLAGS.ot_normalize_cost,
            replace=FLAGS.ot_replace,
        )
    elif FLAGS.model in ["icfm2_accel3", "icfm2"]:
        return SecondOrderConditionalFlowMatcher(
            sigma=sigma,
            sigma_v0=FLAGS.sigma_v0,
            T=FLAGS.horizon_T,
            v1_p_coef=FLAGS.v1_p_coef,
            v1_q_coef=FLAGS.v1_q_coef,
        )
    else:
        raise NotImplementedError(
            f"Unknown model {FLAGS.model}, must be one of ['otcfm2_accel3', 'icfm2_accel3']"
        )


def train(argv):
    del argv
    print(
        "lr, total_steps, ema decay, save_step:",
        FLAGS.lr,
        FLAGS.total_steps,
        FLAGS.ema_decay,
        FLAGS.save_step,
    )
    print(
        "2nd-order Scheme B config:",
        {
            "model": FLAGS.model,
            "sigma_v0": FLAGS.sigma_v0,
            "T": FLAGS.horizon_T,
            "v1_p_coef": FLAGS.v1_p_coef,
            "v1_q_coef": FLAGS.v1_q_coef,
            "loss_a_weight": FLAGS.loss_a_weight,
            "short_rollout_weight": FLAGS.short_rollout_weight,
            "taylor2_weight": FLAGS.taylor2_weight,
            "va_int_weight": FLAGS.va_int_weight,
            "xv_int_weight": FLAGS.xv_int_weight,
            "num_channel": FLAGS.num_channel,
            "num_res_blocks": FLAGS.num_res_blocks,
            "channel_mult": FLAGS.channel_mult,
            "attention_resolutions": FLAGS.attention_resolutions,
        },
    )

    dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        ),
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=FLAGS.batch_size,
        shuffle=True,
        num_workers=FLAGS.num_workers,
        drop_last=True,
    )
    datalooper = infiniteloop(dataloader)

    # True 3-channel acceleration UNet:
    # input z=[x,v] has 6 channels, output is directly 3-channel acceleration (no slicing wrapper).
    channel_mult = _parse_channel_mult(FLAGS.channel_mult)
    net_model = UNetModelWrapper(
        dim=(6, 32, 32),
        num_res_blocks=FLAGS.num_res_blocks,
        num_channels=FLAGS.num_channel,
        channel_mult=channel_mult,
        num_heads=FLAGS.num_heads,
        num_head_channels=FLAGS.num_head_channels,
        attention_resolutions=FLAGS.attention_resolutions,
        dropout=FLAGS.dropout,
    ).to(device)
    net_model = _replace_unet_output_channels(net_model, out_channels=3).to(device)
    ema_model = copy.deepcopy(net_model)

    optim = torch.optim.Adam(net_model.parameters(), lr=FLAGS.lr)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=warmup_lr)

    if FLAGS.parallel:
        print(
            "Warning: parallel training may perform slightly worse than single GPU training "
            "due to statistics computation in DataParallel."
        )
        net_model = torch.nn.DataParallel(net_model)
        ema_model = torch.nn.DataParallel(ema_model)

    model_size = 0
    for param in net_model.parameters():
        model_size += param.data.nelement()
    print("Model params: %.2f M" % (model_size / 1024 / 1024))

    FM = build_matcher()

    savedir = os.path.join(FLAGS.output_dir, FLAGS.model)
    os.makedirs(savedir, exist_ok=True)

    with trange(FLAGS.total_steps, dynamic_ncols=True) as pbar:
        for step in pbar:
            optim.zero_grad()

            x1 = next(datalooper).to(device)
            x0 = torch.randn_like(x1)

            # returns (t, z_t, u_t, aux), where z_t=[x_t,v_t], u_t=[v_t,a_t]
            t, zt, ut, aux = FM.sample_location_and_conditional_flow(x0, x1, return_aux=True)

            c = x1.shape[1]
            xt, vt = zt[:, :c], zt[:, c:]
            tgt_v, tgt_a = ut[:, :c], ut[:, c:]

            pred_a = net_model(t, zt)
            loss_a = torch.mean((pred_a - tgt_a) ** 2)
            loss = FLAGS.loss_a_weight * loss_a

            # Diagnostics
            with torch.no_grad():
                tgt_v_rms = torch.sqrt(torch.mean(tgt_v ** 2) + 1e-12)
                tgt_a_rms = torch.sqrt(torch.mean(tgt_a ** 2) + 1e-12)
                pred_a_rms = torch.sqrt(torch.mean(pred_a ** 2) + 1e-12)

            # Auxiliary consistency losses
            short_roll_loss = torch.zeros((), device=device, dtype=x1.dtype)
            taylor2_loss = torch.zeros((), device=device, dtype=x1.dtype)
            va_int_loss = torch.zeros((), device=device, dtype=x1.dtype)
            xv_int_loss = torch.zeros((), device=device, dtype=x1.dtype)

            aux_scale = _linear_warm(
                step,
                int(max(FLAGS.aux_cons_start_step, 0)),
                int(max(FLAGS.aux_cons_warmup_steps, 0)),
                0.0,
                1.0,
            )

            cur_short_w = float(max(FLAGS.short_rollout_weight, 0.0)) * aux_scale
            cur_taylor2_w = float(max(FLAGS.taylor2_weight, 0.0)) * aux_scale
            cur_va_int_w = float(max(FLAGS.va_int_weight, 0.0)) * aux_scale
            cur_xv_int_w = float(max(FLAGS.xv_int_weight, 0.0)) * aux_scale

            any_aux = (cur_short_w + cur_taylor2_w + cur_va_int_w + cur_xv_int_w) > 0.0
            if any_aux and FLAGS.aux_cons_dtau_max > 0.0:
                B = x1.shape[0]
                dtau = torch.empty(B, device=device, dtype=x1.dtype).uniform_(
                    float(max(FLAGS.aux_cons_dtau_min, 0.0)),
                    float(max(FLAGS.aux_cons_dtau_max, 0.0)),
                )
                tau2 = (t + dtau).clamp(max=1.0)
                dtau_eff = (tau2 - t).clamp_min(0.0)
                dt_real = (dtau_eff * float(FLAGS.horizon_T)).view(B, 1, 1, 1)

                x_tgt2, v_tgt2, _ = bridge_hermite_cubic(
                    aux["x0"], aux["v0"], aux["x1"], aux["v1"], tau2, FLAGS.horizon_T
                )
                z_tgt2 = torch.cat([x_tgt2, v_tgt2], dim=1)

                # second accel eval at tau2 / bridge target state (good for integral consistency)
                pred_a2 = net_model(tau2, z_tgt2)

                # (A) Short-rollout dynamic consistency
                if cur_short_w > 0.0 and FLAGS.short_rollout_steps > 0:
                    z_roll = short_rollout_euler_augmented_accel(
                        net_model,
                        zt,
                        t,
                        dtau_eff,
                        steps=FLAGS.short_rollout_steps,
                        horizon_T=FLAGS.horizon_T,
                        c=c,
                    )
                    x_roll, v_roll = z_roll[:, :c], z_roll[:, c:]
                    x_roll_term = torch.mean((x_roll - x_tgt2) ** 2)
                    v_roll_term = torch.mean((v_roll - v_tgt2) ** 2)
                    short_roll_loss = x_roll_term + float(max(FLAGS.short_rollout_v_weight, 0.0)) * v_roll_term
                    loss = loss + cur_short_w * short_roll_loss

                # (B) Taylor2 position consistency: x + dt*v + 1/2 dt^2 a_t
                if cur_taylor2_w > 0.0:
                    x_taylor2 = xt + dt_real * vt + 0.5 * (dt_real ** 2) * pred_a
                    taylor2_loss = torch.mean((x_taylor2 - x_tgt2) ** 2)
                    loss = loss + cur_taylor2_w * taylor2_loss

                # (C) v <- a trapezoidal consistency: v + dt/2 (a_t + a_{t+dt})
                if cur_va_int_w > 0.0:
                    v_from_a = vt + 0.5 * dt_real * (pred_a + pred_a2)
                    va_int_loss = torch.mean((v_from_a - v_tgt2) ** 2)
                    loss = loss + cur_va_int_w * va_int_loss

                # (D) x-from-a double-integral consistency under linear-a assumption
                if cur_xv_int_w > 0.0:
                    x_from_a = xt + dt_real * vt + (dt_real ** 2) * (2.0 * pred_a + pred_a2) / 6.0
                    xv_int_loss = torch.mean((x_from_a - x_tgt2) ** 2)
                    loss = loss + cur_xv_int_w * xv_int_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net_model.parameters(), FLAGS.grad_clip)
            optim.step()
            sched.step()
            ema(net_model, ema_model, FLAGS.ema_decay)

            pbar.set_postfix(
                loss=float(loss.detach().cpu()),
                la=float(loss_a.detach().cpu()),
                lsr=float(short_roll_loss.detach().cpu()),
                lt2=float(taylor2_loss.detach().cpu()),
                lva=float(va_int_loss.detach().cpu()),
                lxv=float(xv_int_loss.detach().cpu()),
                rv=float(tgt_v_rms.detach().cpu()),
                ra=float(tgt_a_rms.detach().cpu()),
                pa=float(pred_a_rms.detach().cpu()),
            )

            if FLAGS.save_step > 0 and step % FLAGS.save_step == 0:
                generate_samples_2nd_schemeB(
                    net_model,
                    FLAGS.parallel,
                    savedir,
                    step,
                    sigma_v0=FLAGS.sigma_v0,
                    sample_steps=FLAGS.sample_steps,
                    num_images=FLAGS.num_sample_images,
                    net_="normal",
                )
                generate_samples_2nd_schemeB(
                    ema_model,
                    FLAGS.parallel,
                    savedir,
                    step,
                    sigma_v0=FLAGS.sigma_v0,
                    sample_steps=FLAGS.sample_steps,
                    num_images=FLAGS.num_sample_images,
                    net_="ema",
                )
                torch.save(
                    {
                        "net_model": net_model.state_dict(),
                        "ema_model": ema_model.state_dict(),
                        "sched": sched.state_dict(),
                        "optim": optim.state_dict(),
                        "step": step,
                        "flags": FLAGS.flag_values_dict(),
                    },
                    os.path.join(savedir, f"{FLAGS.model}_cifar10_weights_step_{step}.pt"),
                )


if __name__ == "__main__":
    app.run(train)
