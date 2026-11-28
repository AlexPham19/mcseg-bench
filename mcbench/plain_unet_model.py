"""
Plain U-Net model for binary grayscale image segmentation.

Input
-----
    images: float tensor [B, 1, H, W]
    Values should already be normalized by the shared benchmark normalization:
    positive-pixel 1st/99.5th percentiles, clipped to [0, 1].

Output
------
    logits: float tensor [B, 1, H, W]
    Raw foreground logits (do not apply sigmoid inside the model).

"""

from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


Checkpoint = Optional[Union[str, Path]]


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolution -> GroupNorm -> ReLU layers."""
    if out_channels % 4 != 0:
        raise ValueError("All feature widths must be divisible by 4 for GroupNorm(4).")

    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(num_groups=4, num_channels=out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.GroupNorm(num_groups=4, num_channels=out_channels),
        nn.ReLU(inplace=True),
    )


class PlainUNet(nn.Module):
    

    def __init__(self, in_channels: int = 1, out_channels: int = 1,
                 base_features: int = 16):
        super().__init__()

        if in_channels != 1 or out_channels != 1:
            raise ValueError("This benchmark model is defined for 1 input and 1 output channel.")
        if base_features % 4 != 0:
            raise ValueError("base_features must be divisible by 4.")

        f1 = base_features
        f2 = base_features * 2
        f3 = base_features * 4

        self.encoder1 = _conv_block(in_channels, f1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.encoder2 = _conv_block(f1, f2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = _conv_block(f2, f3)

        self.up2 = nn.Conv2d(f3, f2, kernel_size=1)
        self.decoder2 = _conv_block(f2 + f2, f2)

        self.up1 = nn.Conv2d(f2, f1, kernel_size=1)
        self.decoder1 = _conv_block(f1 + f1, f1)

        self.output = nn.Conv2d(f1, out_channels, kernel_size=1)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    @staticmethod
    def _upsample_and_concat(x: torch.Tensor, skip: torch.Tensor,
                             projection: nn.Module) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                          align_corners=False)
        x = projection(x)
        return torch.cat((skip, x), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B, C, H, W] input, received shape {tuple(x.shape)}.")
        if x.shape[1] != 1:
            raise ValueError(f"Expected one input channel, received {x.shape[1]}.")
        h, w = x.shape[-2:]
        if h % 4 != 0 or w % 4 != 0:
            raise ValueError(
                f"Input height and width must be divisible by 4; received {(h, w)}."
            )

        skip1 = self.encoder1(x)
        skip2 = self.encoder2(self.pool1(skip1))
        x = self.bottleneck(self.pool2(skip2))

        x = self._upsample_and_concat(x, skip2, self.up2)
        x = self.decoder2(x)

        x = self._upsample_and_concat(x, skip1, self.up1)
        x = self.decoder1(x)

        return self.output(x)


def build(checkpoint: Checkpoint = None, map_location: str = "cpu",
          strict: bool = True) -> PlainUNet:
    
    model = PlainUNet()

    if checkpoint is not None:
        checkpoint_path = Path(checkpoint).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        try:
            saved = torch.load(checkpoint_path, map_location=map_location,
                               weights_only=True)
        except TypeError:  # Compatibility with older PyTorch versions
            saved = torch.load(checkpoint_path, map_location=map_location)

        if isinstance(saved, dict):
            for key in ("model_state_dict", "state_dict", "model"):
                if key in saved and isinstance(saved[key], dict):
                    saved = saved[key]
                    break

        if not isinstance(saved, dict):
            raise TypeError("Checkpoint must contain a PyTorch state dictionary.")

        model.load_state_dict(saved, strict=strict)

    return model


if __name__ == "__main__":
    # Lightweight architecture/output-shape check.
    model = build()
    sample = torch.zeros(2, 1, 256, 256)
    with torch.no_grad():
        prediction = model(sample)
    print("Plain U-Net input :", tuple(sample.shape))
    print("Plain U-Net output:", tuple(prediction.shape))
