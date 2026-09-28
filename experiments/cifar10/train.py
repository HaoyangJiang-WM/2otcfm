# train.py
# ============================================================
# VTV-FM (Variational Terminal-Velocity Flow Matching) on CIFAR-10,
# latent-v1 regime (Section 4.3 of the paper).
#
# Per iteration (Algorithm 1):
#   1. sample source (x0, v0) ~ N(0, I) x N(0, sigma^2 I) and a CIFAR-10 batch x1;
#   2. build the projected cost C*_T (Eq. 6), solve mini-batch OT with Sinkhorn,
#      and sample matched pairs (i, j) from the plan;
#   3. complete the terminal velocity with the closure v1* (Eq. 5);
#   4. sample t ~ U(0, T), tau = t / T, and evaluate the minimum-acceleration
#      bridge (x*_t, v*_t, a*_t) (Proposition 3.1);
#   5. minimize L_total = L_acc + lambda_va L_va + lambda_xv L_xv + lambda_ADM L_ADM
#      (Eqs. 9, 10a, 10b, 11).
#
# Acceleration matching only (Table 3 setting):
#   --lambda_va 0 --lambda_xv 0 --lambda_adm 0
# Full objective (Table 4, last row; default): all three set to 0.1 (Appendix D.2).
# ============================================================

import copy
import math
import os

import torch
from absl import app, flags
from torchvision import datasets, transforms
from torchvision.utils import save_image
from tqdm import trange

from vtvfm.losses import acceleration_divergence_loss, local_consistency_losses
from vtvfm.matcher import VTVFMatcher, bridge_hermite_cubic
from vtvfm.models import build_acceleration_unet
from vtvfm.samplers import AccelerationField, sample

FLAGS = flags.FLAGS

# -- run ---------------------------------------------------------------------
flags.DEFINE_string("output_dir", "./results/vtvfm", "output directory")
flags.DEFINE_string("resume", "", "checkpoint to resume from; empty = train from scratch")
flags.DEFINE_string("data_root", "./data", "CIFAR-10 root directory")
flags.DEFINE_integer("seed", 0, "random seed")

# -- phase-space prior and bridge ---------------------------------------------
flags.DEFINE_float("sigma_v0", 1.0, "std of the source velocity v0 ~ N(0, sigma^2 I)")
flags.DEFINE_float("horizon_T", 1.0, "transport horizon T")

# -- mini-batch pairing ---------------------------------------------------------
flags.DEFINE_enum("pairing", "ot", ["ot", "independent"],
                  "'ot': pairs sampled from the Sinkhorn plan of C*_T; 'independent': no OT")
flags.DEFINE_enum("ot_method", "sinkhorn", ["sinkhorn", "exact"], "OT solver")
flags.DEFINE_float("ot_reg", 0.05, "Sinkhorn entropic regularization epsilon")
flags.DEFINE_bool("ot_normalize_cost", True,
                  "divide the cost matrix by its maximum before Sinkhorn (epsilon is then relative)")

# -- objective ----------------------------------------------------------------
flags.DEFINE_float("lambda_va", 0.1, "weight of the velocity consistency loss L_va (Eq. 10a)")
flags.DEFINE_float("lambda_xv", 0.1, "weight of the position consistency loss L_xv (Eq. 10b)")
flags.DEFINE_float("lambda_adm", 0.1, "weight of acceleration-divergence matching L_ADM (Eq. 11)")
flags.DEFINE_integer("consistency_steps", 100,
                     "N used for the local consistency window dt = T / N (matches the sampling steps)")
flags.DEFINE_integer("adm_num_probes", 1, "number of Hutchinson probes for the ADM trace estimate")
flags.DEFINE_enum("adm_probe", "rademacher", ["rademacher", "gaussian"], "Hutchinson probe distribution")

# -- network ------------------------------------------------------------------
flags.DEFINE_integer("num_channel", 192, "UNet base channels")
flags.DEFINE_string("channel_mult", "1,2,3,4", "UNet channel multipliers")
flags.DEFINE_string("attention_resolutions", "16,8", "resolutions with self-attention")
flags.DEFINE_integer("num_heads", 4, "attention heads")
flags.DEFINE_integer("num_head_channels", 64, "channels per attention head")
flags.DEFINE_float("dropout", 0.1, "UNet dropout")

# -- optional class conditioning (off by default) -------------------------------
flags.DEFINE_bool("class_cond", False, "class-conditional model with classifier-free guidance")
flags.DEFINE_integer("num_classes", 10, "number of classes when class_cond is set")
flags.DEFINE_float("cfg_dropout", 0.1, "label dropout probability when class_cond is set")

# -- optimization -------------------------------------------------------------
flags.DEFINE_float("lr", 2e-4, "peak learning rate")
flags.DEFINE_float("weight_decay", 1e-4, "AdamW weight decay")
flags.DEFINE_float("grad_clip", 1.0, "gradient clipping norm")
flags.DEFINE_integer("warmup", 5000, "linear LR warmup steps")
flags.DEFINE_integer("total_steps", 400001, "training steps (also the length of the cosine LR decay)")
flags.DEFINE_integer("batch_size", 256, "batch size")
flags.DEFINE_integer("num_workers", 4, "DataLoader workers")
flags.DEFINE_float("ema_decay", 0.99995, "EMA decay")

# -- checkpoints and preview samples -------------------------------------------
flags.DEFINE_integer("save_step", 40000, "checkpoint / preview interval; 0 disables")
flags.DEFINE_enum("preview_sampler", "verlet", ["euler", "heun", "taylor2", "verlet"],
                  "solver for preview grids")
flags.DEFINE_integer("preview_steps", 100, "solver steps for preview grids")
flags.DEFINE_integer("preview_images", 64, "images per preview grid")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def lr_lambda(step: int) -> float:
    """Linear warmup followed by cosine decay."""
    if step < FLAGS.warmup:
        return float(step) / max(FLAGS.warmup, 1)
    progress = float(step - FLAGS.warmup) / max(FLAGS.total_steps - FLAGS.warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


@torch.no_grad()
def ema_update(source: torch.nn.Module, target: torch.nn.Module, decay: float):
    src = source.state_dict()
    for k, v in target.state_dict().items():
        v.copy_(v * decay + src[k] * (1.0 - decay))


def infinite_loader(loader):
    while True:
        yield from loader


def model_config() -> dict:
    return dict(
        num_channel=FLAGS.num_channel,
        channel_mult=[int(c) for c in FLAGS.channel_mult.split(",")],
        attention_resolutions=FLAGS.attention_resolutions,
        num_heads=FLAGS.num_heads,
        num_head_channels=FLAGS.num_head_channels,
        dropout=FLAGS.dropout,
        class_cond=FLAGS.class_cond,
        num_classes=FLAGS.num_classes,
    )


@torch.no_grad()
def save_preview(model, step: int, savedir: str, tag: str):
    model.eval()
    n = FLAGS.preview_images
    labels = None
    if FLAGS.class_cond:
        labels = torch.arange(n, device=device) % FLAGS.num_classes
    field = AccelerationField(model, labels=labels, guidance_scale=1.0,
                              num_classes=FLAGS.num_classes)
    x0 = torch.randn(n, 3, 32, 32, device=device)
    v0 = FLAGS.sigma_v0 * torch.randn_like(x0)
    xT, _ = sample(field, x0, v0, sampler=FLAGS.preview_sampler,
                   steps=FLAGS.preview_steps, T=FLAGS.horizon_T)
    img = (xT.clamp(-1, 1) + 1) / 2
    save_image(img, os.path.join(savedir, f"{tag}_step{step}_{FLAGS.preview_sampler}.png"), nrow=8)
    model.train()


def train(argv):
    del argv
    torch.manual_seed(FLAGS.seed)
    T = float(FLAGS.horizon_T)

    dataset = datasets.CIFAR10(
        root=FLAGS.data_root, train=True, download=True,
        transform=transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]),
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=FLAGS.batch_size, shuffle=True,
        num_workers=FLAGS.num_workers, drop_last=True,
    )
    data = infinite_loader(loader)

    cfg = model_config()
    net = build_acceleration_unet(**cfg).to(device)
    ema_net = copy.deepcopy(net)
    print(f"[Model] a_theta UNet, {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params")

    optim = torch.optim.AdamW(net.parameters(), lr=FLAGS.lr,
                              weight_decay=FLAGS.weight_decay, betas=(0.9, 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lr_lambda)

    matcher = VTVFMatcher(
        sigma_v0=FLAGS.sigma_v0, T=T, pairing=FLAGS.pairing,
        ot_method=FLAGS.ot_method, ot_reg=FLAGS.ot_reg,
        ot_normalize_cost=FLAGS.ot_normalize_cost,
    )

    start_step = 0
    if FLAGS.resume:
        ckpt = torch.load(FLAGS.resume, map_location=device, weights_only=False)
        net.load_state_dict(ckpt["net_model"])
        ema_net.load_state_dict(ckpt["ema_model"])
        optim.load_state_dict(ckpt["optim"])
        sched.load_state_dict(ckpt["sched"])
        start_step = ckpt["step"] + 1
        print(f"[Resume] {FLAGS.resume} (continuing from step {start_step})")

    os.makedirs(FLAGS.output_dir, exist_ok=True)
    print(f"[Config] pairing={FLAGS.pairing} ({FLAGS.ot_method}, eps={FLAGS.ot_reg})  "
          f"lambda_va={FLAGS.lambda_va}  lambda_xv={FLAGS.lambda_xv}  "
          f"lambda_adm={FLAGS.lambda_adm}  class_cond={FLAGS.class_cond}")

    use_cons = FLAGS.lambda_va > 0 or FLAGS.lambda_xv > 0
    use_adm = FLAGS.lambda_adm > 0
    delta = 1.0 / FLAGS.consistency_steps  # normalized consistency step, dt = T * delta

    with trange(start_step, FLAGS.total_steps, dynamic_ncols=True) as pbar:
        for step in pbar:
            optim.zero_grad(set_to_none=True)

            x1, labels = next(data)
            x1, labels = x1.to(device), labels.to(device)
            B, c = x1.shape[0], x1.shape[1]
            x0 = torch.randn_like(x1)

            # pairing, closure, and bridge supervision at tau = t / T, t ~ U(0, T)
            tau = torch.rand(B, device=device, dtype=x1.dtype)
            s = matcher.sample(x0, x1, tau=tau)
            xt, vt, at = s["xt"], s["vt"], s["at"]

            y = None
            if FLAGS.class_cond:
                y = labels[s["pair_j"]].clone()
                y[torch.rand(B, device=device) < FLAGS.cfg_dropout] = FLAGS.num_classes

            zt = torch.cat([xt, vt], dim=1).detach()
            if use_adm:
                zt.requires_grad_(True)
            a_pred = net(tau, zt, y=y)

            # acceleration matching, Eq. (9)
            loss_acc = torch.mean((a_pred - at) ** 2)
            loss = loss_acc

            # local phase-space consistency, Eqs. (10a), (10b)
            loss_va = torch.zeros((), device=device)
            loss_xv = torch.zeros((), device=device)
            if use_cons:
                tau2 = (tau + delta).clamp(max=1.0)
                dt = ((tau2 - tau) * T).view(B, 1, 1, 1)
                x2, v2, _ = bridge_hermite_cubic(s["x0"], s["v0"], s["x1"], s["v1"], tau2, T)
                loss_va, loss_xv = local_consistency_losses(
                    xt, vt, a_pred, x2, v2, dt
                )
                loss = loss + FLAGS.lambda_va * loss_va + FLAGS.lambda_xv * loss_xv

            # acceleration-divergence matching, Eq. (11), latent-v1 target -3
            loss_adm = torch.zeros((), device=device)
            if use_adm:
                loss_adm = acceleration_divergence_loss(
                    a_pred,
                    zt,
                    tau,
                    position_channels=c,
                    horizon=T,
                    num_probes=FLAGS.adm_num_probes,
                    probe=FLAGS.adm_probe,
                    target=-3.0,
                )
                loss = loss + FLAGS.lambda_adm * loss_adm

            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), FLAGS.grad_clip)
            optim.step()
            sched.step()
            ema_update(net, ema_net, FLAGS.ema_decay)

            pbar.set_postfix(
                loss=f"{loss.item():.4f}", acc=f"{loss_acc.item():.4f}",
                va=f"{loss_va.item():.2e}", xv=f"{loss_xv.item():.2e}",
                adm=f"{loss_adm.item():.4f}",
            )

            if FLAGS.save_step > 0 and step % FLAGS.save_step == 0:
                save_preview(ema_net, step, FLAGS.output_dir, "ema")
                torch.save(
                    {
                        "net_model": net.state_dict(),
                        "ema_model": ema_net.state_dict(),
                        "optim": optim.state_dict(),
                        "sched": sched.state_dict(),
                        "step": step,
                        "model_config": cfg,
                        "sigma_v0": FLAGS.sigma_v0,
                        "horizon_T": T,
                        "flags": FLAGS.flag_values_dict(),
                    },
                    os.path.join(FLAGS.output_dir, f"vtvfm_cifar10_step{step}.pt"),
                )


if __name__ == "__main__":
    app.run(train)
