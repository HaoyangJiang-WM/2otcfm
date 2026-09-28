from .unet.unet import UNetModelWrapper


def build_acceleration_unet(num_channel: int = 192,
                            channel_mult=(1, 2, 3, 4),
                            attention_resolutions: str = "16,8",
                            num_heads: int = 4,
                            num_head_channels: int = 64,
                            dropout: float = 0.1,
                            class_cond: bool = False,
                            num_classes: int = 10,
                            img_channels: int = 3,
                            img_size: int = 32):
    """UNet acceleration field a_theta(x, v, tau) for CIFAR-10.

    Input: the phase-space state z = [x, v] with 2 * img_channels channels.
    Output: the acceleration with img_channels channels.
    With class_cond=True the class embedding has num_classes + 1 entries;
    the last one is the null label used for classifier-free guidance.
    """
    return UNetModelWrapper(
        dim=(2 * img_channels, img_size, img_size),
        out_channels=img_channels,
        num_res_blocks=2,
        num_channels=num_channel,
        channel_mult=list(channel_mult),
        num_heads=num_heads,
        num_head_channels=num_head_channels,
        attention_resolutions=attention_resolutions,
        dropout=dropout,
        class_cond=class_cond,
        num_classes=num_classes + 1,
    )
