"""Train and evaluate VTV-FM on the seven low-dimensional paper datasets."""

import argparse
import copy
import csv
import math
from pathlib import Path

import numpy as np
import ot
import torch
from torch import nn
from tqdm import trange

from experiments.toy_2d.datasets import DATASETS, sample_dataset
from vtvfm.losses import acceleration_divergence_loss, local_consistency_losses
from vtvfm.matcher import VTVFMatcher, bridge_hermite_cubic
from vtvfm.samplers import AccelerationField, sample


class AccelerationMLP(nn.Module):
    """Time-conditioned acceleration field for two-dimensional experiments."""

    def __init__(self, hidden: int = 512, depth: int = 6, frequencies: int = 16) -> None:
        super().__init__()
        self.register_buffer("frequency", torch.logspace(0, 2, frequencies))
        time_features = 2 * frequencies
        layers = [nn.Linear(4 + time_features, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.SiLU()])
        layers.append(nn.Linear(hidden, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, tau: torch.Tensor, state: torch.Tensor, y=None) -> torch.Tensor:
        del y
        angles = 2 * math.pi * tau[:, None] * self.frequency[None]
        embedding = torch.cat([angles.sin(), angles.cos()], dim=1)
        return self.network(torch.cat([state, embedding], dim=1))


def update_ema(source: nn.Module, target: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for source_parameter, target_parameter in zip(source.parameters(), target.parameters()):
            target_parameter.lerp_(source_parameter, 1.0 - decay)


@torch.no_grad()
def evaluate(model: nn.Module, dataset: str, args, device: torch.device) -> float:
    model.eval()
    torch.manual_seed(args.seed + 10_000)
    x0 = torch.randn(args.eval_samples, 2, device=device)
    v0 = args.sigma_v0 * torch.randn_like(x0)
    generated, _ = sample(
        AccelerationField(model), x0, v0, sampler=args.sampler,
        steps=args.sample_steps, T=args.horizon,
    )
    target = sample_dataset(dataset, args.eval_samples, device)
    cost = torch.cdist(generated, target).square().cpu().numpy()
    weights = np.full(args.eval_samples, 1.0 / args.eval_samples)
    return float(np.sqrt(ot.emd2(weights, weights, cost)))


def train_dataset(dataset: str, args, device: torch.device) -> float:
    torch.manual_seed(args.seed)
    model = AccelerationMLP(args.hidden, args.depth).to(device)
    ema_model = copy.deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    matcher = VTVFMatcher(
        sigma_v0=args.sigma_v0,
        T=args.horizon,
        ot_method=args.ot_method,
        ot_reg=args.ot_reg,
    )
    delta = 1.0 / args.sample_steps

    progress = trange(args.steps, desc=dataset, dynamic_ncols=True)
    for step in progress:
        x0 = torch.randn(args.batch_size, 2, device=device)
        x1 = sample_dataset(dataset, args.batch_size, device)
        tau = torch.rand(args.batch_size, device=device)
        bridge = matcher.sample(x0, x1, tau)
        state = torch.cat([bridge["xt"], bridge["vt"]], dim=1).detach()
        if args.lambda_adm > 0:
            state.requires_grad_(True)
        prediction = model(tau, state)
        loss_acc = (prediction - bridge["at"]).square().mean()
        loss = loss_acc

        if args.lambda_va > 0 or args.lambda_xv > 0:
            tau_next = (tau + delta).clamp(max=1.0)
            dt = ((tau_next - tau) * args.horizon).unsqueeze(1)
            x_next, v_next, _ = bridge_hermite_cubic(
                bridge["x0"], bridge["v0"], bridge["x1"], bridge["v1"],
                tau_next, args.horizon,
            )
            loss_va, loss_xv = local_consistency_losses(
                bridge["xt"], bridge["vt"], prediction, x_next, v_next, dt
            )
            loss = loss + args.lambda_va * loss_va + args.lambda_xv * loss_xv

        if args.lambda_adm > 0:
            loss_adm = acceleration_divergence_loss(
                prediction, state, tau, 2, args.horizon,
                num_probes=1, probe="rademacher", target=-3.0,
            )
            loss = loss + args.lambda_adm * loss_adm

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        update_ema(model, ema_model, args.ema_decay)
        if step % 100 == 0:
            progress.set_postfix(loss=f"{loss.item():.4f}")

    output = Path(args.output_dir) / dataset
    output.mkdir(parents=True, exist_ok=True)
    torch.save({
        "ema_model": ema_model.state_dict(),
        "model_config": {"hidden": args.hidden, "depth": args.depth},
        "dataset": dataset,
        "args": vars(args),
    }, output / "vtvfm.pt")
    return evaluate(ema_model, dataset, args, device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", *DATASETS], default="all")
    parser.add_argument("--output_dir", default="results/toy_2d")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--depth", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--ema_decay", type=float, default=0.9999)
    parser.add_argument("--sigma_v0", type=float, default=1.0)
    parser.add_argument("--horizon", type=float, default=1.0)
    parser.add_argument("--ot_method", choices=["sinkhorn", "exact"], default="sinkhorn")
    parser.add_argument("--ot_reg", type=float, default=0.05)
    parser.add_argument("--lambda_va", type=float, default=0.1)
    parser.add_argument("--lambda_xv", type=float, default=0.1)
    parser.add_argument("--lambda_adm", type=float, default=0.1)
    parser.add_argument("--sampler", choices=["heun", "taylor2", "verlet"], default="heun")
    parser.add_argument("--sample_steps", type=int, default=100)
    parser.add_argument("--eval_samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = list(DATASETS) if args.dataset == "all" else [args.dataset]
    rows = [(name, train_dataset(name, args, device)) for name in selected]
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "w2"])
        writer.writerows(rows)
    for name, score in rows:
        print(f"{name}: W2={score:.6f}")


if __name__ == "__main__":
    main()
