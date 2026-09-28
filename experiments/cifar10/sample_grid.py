# sample_grid.py
# ============================================================
# Qualitative CIFAR-10 samples (Figure 4): 100-step Velocity Verlet by default.
# Writes 8x8 grids (plus nearest-neighbor upscaled copies for print) and
# optionally the individual images.
#
# Example:
#   python sample_grid.py --ckpt results/vtvfm/vtvfm_cifar10_step400000.pt --out_dir samples
# ============================================================

import argparse
import json
import os

import torch
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image

from vtvfm.checkpoint import load_checkpoint
from vtvfm.samplers import AccelerationField, sample

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser(description="VTV-FM CIFAR-10 sample grids")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--weights", default="ema_model", choices=["ema_model", "net_model"])
    p.add_argument("--sampler", default="verlet", choices=["euler", "heun", "taylor2", "verlet"])
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--num_grids", type=int, default=16, help="number of candidate grids")
    p.add_argument("--rows", type=int, default=8)
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--padding", type=int, default=2, help="gap between tiles in pixels")
    p.add_argument("--pad_value", type=float, default=1.0, help="1.0 = white, 0.0 = black")
    p.add_argument("--hd_scale", type=int, default=4, help="upscale factor for print copies; <= 1 disables")
    p.add_argument("--save_individuals", action="store_true")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--guidance", type=float, default=1.0,
                   help="CFG scale; only used by class-conditional checkpoints")
    p.add_argument("--out_dir", default="./samples")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    model, info = load_checkpoint(args.ckpt, args.weights, DEVICE)
    cfg = info["model_config"]
    os.makedirs(os.path.join(args.out_dir, "grids"), exist_ok=True)

    per_grid = args.rows * args.cols
    total = args.num_grids * per_grid
    imgs = []
    for start in range(0, total, args.batch_size):
        B = min(args.batch_size, total - start)
        labels = None
        if cfg["class_cond"]:
            labels = torch.arange(start, start + B, device=DEVICE) % cfg["num_classes"]
        field = AccelerationField(model, labels=labels, guidance_scale=args.guidance,
                                  num_classes=cfg["num_classes"])
        x0 = torch.randn(B, 3, 32, 32, device=DEVICE)
        v0 = info["sigma_v0"] * torch.randn_like(x0)
        xT, _ = sample(field, x0, v0, sampler=args.sampler, steps=args.steps, T=info["horizon_T"])
        imgs.append(((xT.clamp(-1, 1) + 1) / 2).cpu())
        print(f"  [{start + B}/{total}] sampled")
    imgs = torch.cat(imgs)

    if args.save_individuals:
        os.makedirs(os.path.join(args.out_dir, "imgs"), exist_ok=True)
        for i, img in enumerate(imgs):
            save_image(img, os.path.join(args.out_dir, "imgs", f"sample_{i:05d}.png"))

    for g in range(args.num_grids):
        batch = imgs[g * per_grid:(g + 1) * per_grid]
        path = os.path.join(args.out_dir, "grids", f"grid_{g:02d}.png")
        grid = make_grid(batch, nrow=args.cols, padding=args.padding, pad_value=args.pad_value)
        save_image(grid, path)
        if args.hd_scale > 1:
            hd = F.interpolate(grid.unsqueeze(0), scale_factor=args.hd_scale, mode="nearest")[0]
            save_image(hd, path.replace(".png", f"_{args.hd_scale}x.png"))

    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump({**vars(args), "step": info["step"]}, f, indent=2)
    print(f"Done. {args.num_grids} grids written to {os.path.join(args.out_dir, 'grids')}")


if __name__ == "__main__":
    main()
