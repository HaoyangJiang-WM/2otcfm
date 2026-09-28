import torch

from .models import build_acceleration_unet


def load_checkpoint(path: str, weights: str = "ema_model", device="cpu"):
    """Load a VTV-FM checkpoint written by train.py.

    Returns (model, info) where model is the acceleration UNet in eval mode and info
    holds model_config, sigma_v0, horizon_T, and step.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["model_config"]
    model = build_acceleration_unet(**cfg).to(device)
    state = {k.replace("module.", "", 1): v for k, v in ckpt[weights].items()}
    model.load_state_dict(state)
    model.eval()
    info = {
        "model_config": cfg,
        "sigma_v0": float(ckpt.get("sigma_v0", 1.0)),
        "horizon_T": float(ckpt.get("horizon_T", 1.0)),
        "step": ckpt.get("step"),
    }
    return model, info
