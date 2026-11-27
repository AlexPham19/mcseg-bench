
import torch
import torch.nn as nn
import torch.nn.functional as F

from efficientnet_pytorch import EfficientNet


class DecoderBlock(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels + skip_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, skip):
        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        x = torch.cat([x, skip], dim=1)

        return self.conv(x)


class EfficientNetB5UNet(nn.Module):

    def __init__(self, initialization="random", checkpoint=None):
        super().__init__()

        self.encoder = EfficientNet.from_name(
            "efficientnet-b5",
            in_channels=3,
            image_size=None
        )

        if initialization == "imagenet":

            pretrained = EfficientNet.from_pretrained(
                "efficientnet-b5",
                in_channels=3,
                image_size=None
            )

            self.encoder.load_state_dict(
                pretrained.state_dict(),
                strict=True
            )

            del pretrained

        elif initialization == "mammoclip":

            if checkpoint is None:
                raise ValueError(
                    "Mammo-CLIP checkpoint is required"
                )

            data = torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=False
            )

            encoder_state = {
                k.removeprefix("image_encoder."): v
                for k, v in data["model"].items()
                if k.startswith("image_encoder.")
            }

            result = self.encoder.load_state_dict(
                encoder_state,
                strict=False
            )

            expected_missing = {"_fc.weight", "_fc.bias"}

            if (
                set(result.missing_keys) != expected_missing
                or result.unexpected_keys
            ):
                raise RuntimeError(
                    f"Encoder weight mismatch: {result}"
                )

            print(
                f"Loaded {len(encoder_state)} "
                "Mammo-CLIP encoder entries"
            )

            del data, encoder_state

        elif initialization != "random":
            raise ValueError(
                f"Unknown initialization: {initialization}"
            )

        # Remove the unused classification head.
        self.encoder._fc = nn.Identity()

        # EfficientNet-B5 feature channels.
        self.decoder4 = DecoderBlock(2048, 176, 128)
        self.decoder3 = DecoderBlock(128, 64, 64)
        self.decoder2 = DecoderBlock(64, 40, 32)
        self.decoder1 = DecoderBlock(32, 24, 16)

        self.segmentation_head = nn.Conv2d(
            16, 1, kernel_size=1
        )

    def forward(self, x):

        input_size = x.shape[-2:]

        # Convert grayscale input to three channels.
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        features = self.encoder.extract_endpoints(x)

        x = self.decoder4(
            features["reduction_6"],
            features["reduction_4"]
        )

        x = self.decoder3(x, features["reduction_3"])
        x = self.decoder2(x, features["reduction_2"])
        x = self.decoder1(x, features["reduction_1"])

        x = self.segmentation_head(x)

        return F.interpolate(
            x,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )
