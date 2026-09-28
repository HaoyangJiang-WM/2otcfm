"""Evaluate one VTV-FM PDE checkpoint with the paper's three metric families."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from vtvfm.checkpoint import load_checkpoint
from vtvfm.samplers import AccelerationField, sample


def squared_distances(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (x.square().sum(1, keepdim=True) + y.square().sum(1)[None] - 2 * x @ y.T).clamp_min(0)


def rbf_mmd(x: torch.Tensor, y: torch.Tensor) -> float:
    combined = torch.cat([x, y])
    if combined.shape[0] > 512:
        combined = combined[torch.randperm(combined.shape[0])[:512]]
    positive = squared_distances(combined, combined)
    positive = positive[positive > 0]
    sigma = torch.sqrt(torch.median(positive) / 2).clamp_min(1e-6)
    kxx = torch.exp(-squared_distances(x, x) / (2 * sigma.square()))
    kyy = torch.exp(-squared_distances(y, y) / (2 * sigma.square()))
    kxy = torch.exp(-squared_distances(x, y) / (2 * sigma.square()))
    value = kxx.mean() + kyy.mean() - 2 * kxy.mean()
    return float(value.clamp_min(0).sqrt())


def radial_power_spectrum(fields: torch.Tensor) -> np.ndarray:
    height, width = fields.shape[-2:]
    power = torch.fft.fft2(fields).abs().square().mean(0)
    ky = torch.fft.fftfreq(height, device=fields.device)
    kx = torch.fft.fftfreq(width, device=fields.device)
    grid_y, grid_x = torch.meshgrid(ky, kx, indexing="ij")
    radius = torch.sqrt(grid_x.square() + grid_y.square())
    bins = torch.linspace(0, radius.max(), min(height, width) // 2 + 1, device=fields.device)
    values = []
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (radius >= lower) & (radius < upper)
        if mask.any():
            values.append(power[mask].mean().item())
    return np.asarray(values)


def psd_log_l2(real: torch.Tensor, generated: torch.Tensor) -> float:
    real_psd, generated_psd = radial_power_spectrum(real), radial_power_spectrum(generated)
    count = min(len(real_psd), len(generated_psd))
    return float(np.sqrt(np.mean((np.log(real_psd[:count] + 1e-12) - np.log(generated_psd[:count] + 1e-12)) ** 2)))


def ns2d_derivative_norm(fields: torch.Tensor, viscosity: float) -> torch.Tensor:
    size = fields.shape[-1]
    frequency = 2 * math.pi * torch.fft.fftfreq(size, device=fields.device)
    ky, kx = torch.meshgrid(frequency, frequency, indexing="ij")
    laplacian = -(kx.square() + ky.square())
    derivative = torch.fft.ifft2(laplacian * torch.fft.fft2(fields)).real * viscosity
    return derivative.square().mean((1, 2)).sqrt()


def ks2d_derivative_norm(fields: torch.Tensor, domain_length: float) -> torch.Tensor:
    size = fields.shape[-1]
    frequency = 2 * math.pi * torch.fft.fftfreq(size, d=domain_length / size, device=fields.device)
    ky, kx = torch.meshgrid(frequency, frequency, indexing="ij")
    spectrum = torch.fft.fft2(fields)
    ux = torch.fft.ifft2(1j * kx * spectrum).real
    uy = torch.fft.ifft2(1j * ky * spectrum).real
    k2 = kx.square() + ky.square()
    linear = torch.fft.ifft2((k2 - k2.square()) * spectrum).real
    derivative = linear - 0.5 * (ux.square() + uy.square())
    return derivative.square().mean((1, 2)).sqrt()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--sampler", choices=["heun", "taylor2", "verlet", "dopri5"], default="heun")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--output", default="pde_metrics.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model, info = load_checkpoint(args.checkpoint, device=device)
    payload = torch.load(args.dataset, map_location="cpu", weights_only=False)
    real = payload["snapshot"].float()[: args.samples]
    if real.ndim == 4:
        real = real[:, 0]
    normalization = checkpoint["normalization"]
    mean = torch.as_tensor(normalization["field_mean"]).float()
    std = torch.as_tensor(normalization["field_std"]).float()

    generated_batches = []
    for start in range(0, args.samples, args.batch_size):
        count = min(args.batch_size, args.samples - start)
        x0 = torch.randn(count, 1, real.shape[-2], real.shape[-1], device=device)
        v0 = info["sigma_v0"] * torch.randn_like(x0)
        x_t, _ = sample(
            AccelerationField(model), x0, v0, sampler=args.sampler,
            steps=args.steps, T=info["horizon_T"],
        )
        generated_batches.append(x_t[:, 0].cpu() * std + mean)
    generated = torch.cat(generated_batches)

    real_flat, generated_flat = real.flatten(1), generated.flatten(1)
    system = checkpoint["system"]
    if system == "ns2d":
        viscosity = float(payload.get("viscosity", checkpoint.get("metadata", {}).get("viscosity", 1e-3)))
        real_derivative = ns2d_derivative_norm(real, viscosity)
        generated_derivative = ns2d_derivative_norm(generated, viscosity)
    else:
        domain_length = float(payload.get("L", checkpoint.get("metadata", {}).get("L", 64.0)))
        real_derivative = ks2d_derivative_norm(real, domain_length)
        generated_derivative = ks2d_derivative_norm(generated, domain_length)

    report = {
        "system": system,
        "sampler": args.sampler,
        "steps": args.steps,
        "samples": args.samples,
        "mmd": rbf_mmd(real_flat, generated_flat),
        "psd_log_l2": psd_log_l2(real, generated),
        "derivative_gap": float((real_derivative.mean() - generated_derivative.mean()).abs()),
    }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
