"""Train VTV-FM on NS2D or KS2D snapshots with observed terminal derivatives."""

import argparse
import copy
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import trange

from vtvfm.losses import acceleration_divergence_loss, local_consistency_losses
from vtvfm.matcher import ObservedVTVFMatcher, bridge_hermite_cubic
from vtvfm.models import build_acceleration_unet


class PdeSnapshotDataset(Dataset):
    """Load paired terminal fields and PDE-derived terminal velocities."""

    def __init__(self, path: str) -> None:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if "snapshot" not in payload or "terminal_tangent_phys" not in payload:
            raise KeyError("Dataset must contain 'snapshot' and 'terminal_tangent_phys'")
        self.fields = payload["snapshot"].float()
        self.velocities = payload["terminal_tangent_phys"].float()
        if self.fields.ndim == 3:
            self.fields = self.fields.unsqueeze(1)
        if self.velocities.ndim == 3:
            self.velocities = self.velocities.unsqueeze(1)
        if self.fields.shape != self.velocities.shape:
            raise ValueError("Snapshot and terminal tangent arrays must have identical shapes")

        self.field_mean = self.fields.mean()
        self.field_std = self.fields.std().clamp_min(1e-6)
        self.velocity_mean = self.velocities.mean()
        self.velocity_std = self.velocities.std().clamp_min(1e-6)
        self.fields = (self.fields - self.field_mean) / self.field_std
        self.velocities = (self.velocities - self.velocity_mean) / self.velocity_std
        self.metadata = {
            key: value for key, value in payload.items()
            if key not in {"snapshot", "terminal_tangent_phys"} and not torch.is_tensor(value)
        }

    def __len__(self) -> int:
        return self.fields.shape[0]

    def __getitem__(self, index: int):
        return self.fields[index], self.velocities[index]


def infinite_batches(loader):
    while True:
        yield from loader


@torch.no_grad()
def update_ema(source, target, decay: float) -> None:
    for source_parameter, target_parameter in zip(source.parameters(), target.parameters()):
        target_parameter.lerp_(source_parameter, 1.0 - decay)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="PDE snapshot .pt file")
    parser.add_argument("--system", choices=["ns2d", "ks2d"], required=True)
    parser.add_argument("--output_dir", default="results/pde")
    parser.add_argument("--steps", type=int, default=400_000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--channels", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=5000)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--sigma_v0", type=float, default=1.0)
    parser.add_argument("--horizon", type=float, default=1.0)
    parser.add_argument("--ot_method", choices=["sinkhorn", "exact"], default="sinkhorn")
    parser.add_argument("--ot_reg", type=float, default=0.05)
    parser.add_argument("--lambda_va", type=float, default=0.0)
    parser.add_argument("--lambda_xv", type=float, default=0.0)
    parser.add_argument("--lambda_adm", type=float, default=0.0)
    parser.add_argument("--consistency_steps", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = PdeSnapshotDataset(args.dataset)
    loader = infinite_batches(DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=torch.cuda.is_available(),
    ))
    image_size = dataset.fields.shape[-1]
    model_config = {
        "num_channel": args.channels,
        "channel_mult": [1, 2, 2, 2],
        "attention_resolutions": "16",
        "num_heads": 4,
        "num_head_channels": 64,
        "dropout": 0.1,
        "img_channels": 1,
        "img_size": image_size,
    }
    model = build_acceleration_unet(**model_config).to(device)
    ema_model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def schedule(step: int) -> float:
        if step < args.warmup:
            return step / max(args.warmup, 1)
        progress = (step - args.warmup) / max(args.steps - args.warmup, 1)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    matcher = ObservedVTVFMatcher(
        sigma_v0=args.sigma_v0,
        T=args.horizon,
        ot_method=args.ot_method,
        ot_reg=args.ot_reg,
    )
    output = Path(args.output_dir) / args.system
    output.mkdir(parents=True, exist_ok=True)
    delta = 1.0 / args.consistency_steps

    def checkpoint_payload(step: int) -> dict:
        return {
            "net_model": model.state_dict(),
            "ema_model": ema_model.state_dict(),
            "model_config": model_config,
            "sigma_v0": args.sigma_v0,
            "horizon_T": args.horizon,
            "step": step,
            "system": args.system,
            "normalization": {
                "field_mean": dataset.field_mean,
                "field_std": dataset.field_std,
                "velocity_mean": dataset.velocity_mean,
                "velocity_std": dataset.velocity_std,
            },
            "metadata": dataset.metadata,
            "args": vars(args),
        }

    progress = trange(args.steps, dynamic_ncols=True)
    for step in progress:
        x1, v1 = next(loader)
        x1, v1 = x1.to(device), v1.to(device)
        x0 = torch.randn_like(x1)
        tau = torch.rand(args.batch_size, device=device)
        bridge = matcher.sample(x0, x1, v1, tau)
        state = torch.cat([bridge["xt"], bridge["vt"]], dim=1).detach()
        if args.lambda_adm > 0:
            state.requires_grad_(True)
        acceleration = model(tau, state)
        loss_acc = (acceleration - bridge["at"]).square().mean()
        loss = loss_acc

        if args.lambda_va > 0 or args.lambda_xv > 0:
            tau_next = (tau + delta).clamp(max=1.0)
            dt = ((tau_next - tau) * args.horizon).view(-1, 1, 1, 1)
            x_next, v_next, _ = bridge_hermite_cubic(
                bridge["x0"], bridge["v0"], bridge["x1"], bridge["v1"],
                tau_next, args.horizon,
            )
            loss_va, loss_xv = local_consistency_losses(
                bridge["xt"], bridge["vt"], acceleration, x_next, v_next, dt
            )
            loss = loss + args.lambda_va * loss_va + args.lambda_xv * loss_xv

        if args.lambda_adm > 0:
            loss_adm = acceleration_divergence_loss(
                acceleration, state, tau, 1, args.horizon,
                num_probes=1, probe="rademacher", target=-4.0,
            )
            loss = loss + args.lambda_adm * loss_adm

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        update_ema(model, ema_model, args.ema_decay)
        progress.set_postfix(loss=f"{loss.item():.4f}", acc=f"{loss_acc.item():.4f}")

        if args.save_every and (step + 1) % args.save_every == 0:
            torch.save(checkpoint_payload(step), output / f"vtvfm_step{step + 1}.pt")

    torch.save(checkpoint_payload(args.steps - 1), output / "vtvfm_final.pt")


if __name__ == "__main__":
    main()
