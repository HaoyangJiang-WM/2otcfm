"""Minimal precision-conversion helpers required by the U-Net."""

import torch.nn as nn


def convert_module_to_f16(module: nn.Module) -> None:
    """Convert convolution weights and biases to float16 in place."""
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        module.weight.data = module.weight.data.half()
        if module.bias is not None:
            module.bias.data = module.bias.data.half()


def convert_module_to_f32(module: nn.Module) -> None:
    """Convert convolution weights and biases to float32 in place."""
    if isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
        module.weight.data = module.weight.data.float()
        if module.bias is not None:
            module.bias.data = module.bias.data.float()
