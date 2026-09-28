# eval_fid.py
# ============================================================
# CIFAR-10 FID-50k for a VTV-FM checkpoint (Tables 3 and 4).
#
# FID is computed with clean-fid (legacy_tensorflow mode) against the
# CIFAR-10 training-set statistics. Solvers (Appendix E.6):
#   euler, heun, taylor2, verlet  -- fixed step, --steps N (default 100)
#   dopri5                        -- adaptive; the average NFE is reported
#
# Example:
#   python eval_fid.py --ckpt results/vtvfm/vtvfm_cifar10_step400000.pt --sampler verlet
# ============================================================

import argparse

import torch
from cleanfid import fid

from vtvfm.checkpoint import load_checkpoint
from vtvfm.samplers import AccelerationField, sample

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    p = argparse.ArgumentParser(description="CIFAR-10 FID for VTV-FM")
    p.add_argument("--ckpt", required=True, help="checkpoint written by train.py")
    p.add_argument("--weights", default="ema_model", choices=["ema_model", "net_model"])
    p.add_argument("--sampler", default="verlet",
                   choices=["euler", "heun", "taylor2", "verlet", "dopri5"])
    p.add_argument("--steps", type=int, default=100, help="steps for fixed-step solvers")
    p.add_argument("--tol", type=float, default=1e-4, help="atol = rtol for dopri5")
    p.add_argument("--num_gen", type=int, default=50000, help="number of generated images")
    p.add_argument("--batch_size", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--guidance", type=float, default=1.0,
                   help="CFG scale; only used by class-conditional checkpoints")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    model, info = load_checkpoint(args.ckpt, args.weights, DEVICE)
    cfg = info["model_config"]
    T, sigma_v0 = info["horizon_T"], info["sigma_v0"]
    print(f"[Loaded] {args.weights} at step {info['step']} from {args.ckpt}")
    print(f"[Config] sampler={args.sampler} steps={args.steps} num_gen={args.num_gen} "
          f"class_cond={cfg['class_cond']}")

    nfe = []

    @torch.no_grad()
    def gen(z):
        # clean-fid passes a dummy latent; only its batch size is used
        B = z.shape[0]
        labels = None
        if cfg["class_cond"]:
            labels = torch.randint(0, cfg["num_classes"], (B,), device=DEVICE)
        field = AccelerationField(model, labels=labels, guidance_scale=args.guidance,
                                  num_classes=cfg["num_classes"])
        x0 = torch.randn(B, 3, 32, 32, device=DEVICE)
        v0 = sigma_v0 * torch.randn_like(x0)
        xT, _ = sample(field, x0, v0, sampler=args.sampler, steps=args.steps, T=T,
                       atol=args.tol, rtol=args.tol)
        nfe.append(field.nfe)
        return (xT * 127.5 + 128).clamp(0, 255).to(torch.uint8)

    score = fid.compute_fid(
        gen=gen,
        dataset_name="cifar10",
        dataset_res=32,
        dataset_split="train",
        mode="legacy_tensorflow",
        num_gen=args.num_gen,
        batch_size=args.batch_size,
        z_dim=1,
    )

    avg_nfe = sum(nfe) / max(len(nfe), 1)
    print(f"[Result] sampler={args.sampler} FID={score:.4f} NFE={avg_nfe:.1f}")


if __name__ == "__main__":
    main()
