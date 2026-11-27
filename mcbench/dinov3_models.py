"""DINOv3-based segmentation models: frozen DINOv3 ViT-S/16 backbone (LVD-1689M weights).

Input/output contract is the same as the other architectures: 1-channel patches already normalized by
the shared benchmark normalization (per-image positive percentiles 1/99.5, clipped to [0,1]) in,
1-channel foreground logits at input resolution out. The grayscale patch is repeated into three
channels; like the EfficientNet-B5 variants, the shared normalization is kept instead of the
pretraining-specific (ImageNet mean/std) normalization.

Architectures
    dinov3_linear  frozen DINOv3 ViT-S/16 -> final-layer normalized patch tokens (1/16 resolution)
                   -> BatchNorm + 1x1 conv (linear head) -> bilinear upsampling to input size.
    dinounet_s     official Dino U-Net, ViT-S variant (https://github.com/yifangao112/DinoUNet):
                   frozen DINOv3 + trainable adapter / fidelity-aware projection + U-Net decoder,
                   with the 2D nnU-Net-style decoder settings used by that repository (4 stages, 32-256).

Both depend on a local clone of the Dino U-Net repository (it contains the DINOv3 model code and the
compiled MultiScaleDeformableAttention CUDA op). Point DINOUNET_REPO at that clone.
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

ARCHITECTURES = ("dinov3_linear", "dinounet_s")
MIN_CHECKPOINT_BYTES = 10_000_000  # the ViT-S/16 checkpoint is about 85 MB


def _add_repo():
    repo = Path(os.environ.get("DINOUNET_REPO", "")).expanduser().resolve()
    if not (repo / "dinounet").is_dir():
        raise FileNotFoundError("Set DINOUNET_REPO to a clone of https://github.com/yifangao112/DinoUNet "
                                f"(currently '{os.environ.get('DINOUNET_REPO', '')}')")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))


def _checkpoint(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"DINOv3 checkpoint not found: {path}")
    if path.stat().st_size < MIN_CHECKPOINT_BYTES:
        raise ValueError(f"DINOv3 checkpoint {path} has only {path.stat().st_size} bytes; incomplete download?")
    return str(path.resolve())


def _finalize_backbone(backbone, pretrained):
    """DINOv3 initializes its key-bias masks to NaN; released checkpoints contain the real values.
    Pretrained: fail if anything is still NaN. Not pretrained (rebuilt for prediction, the checkpoint
    state overwrites everything): fill the masks so the module is well defined."""
    if pretrained:
        bad = [n for n, t in [*backbone.named_parameters(), *backbone.named_buffers()] if torch.isnan(t).any()]
        if bad:
            raise RuntimeError(f"DINOv3 backbone has NaN values after loading weights (e.g. {bad[:3]})")
    else:
        for name, buf in backbone.named_buffers():
            if name.endswith("bias_mask"):
                buf.data = torch.nan_to_num(buf.data, nan=1.0)
    backbone.requires_grad_(False)


class _FrozenBackbone(nn.Module):
    """Keeps the frozen backbone in eval mode when the training loop calls model.train()."""

    def train(self, mode=True):
        super().train(mode)
        self.frozen_backbone().eval()
        return self


class DinoV3Linear(_FrozenBackbone):
    def __init__(self, checkpoint=None):
        super().__init__()
        _add_repo()
        from dinounet.dinov3.hub.backbones import dinov3_vits16
        self.backbone = dinov3_vits16(pretrained=False)
        if checkpoint is not None:
            self.backbone.load_state_dict(torch.load(_checkpoint(checkpoint), map_location="cpu"), strict=True)
        _finalize_backbone(self.backbone, checkpoint is not None)
        dim = self.backbone.embed_dim
        self.head = nn.Sequential(nn.BatchNorm2d(dim), nn.Conv2d(dim, 1, kernel_size=1))

    def frozen_backbone(self):
        return self.backbone

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 16 or w % 16:
            raise ValueError("dinov3_linear needs input sides divisible by 16")
        with torch.no_grad():
            tokens = self.backbone.get_intermediate_layers(x.repeat(1, 3, 1, 1), n=1, reshape=True, norm=True)[0]
        return F.interpolate(self.head(tokens), size=(h, w), mode="bilinear", align_corners=False)


class DinoUNetS(_FrozenBackbone):
    ARCH = dict(n_stages=4, features_per_stage=[32, 64, 128, 256], conv_op="torch.nn.modules.conv.Conv2d",
                kernel_sizes=[[3, 3]] * 4, strides=[[1, 1], [2, 2], [2, 2], [2, 2]],
                n_conv_per_stage=[2, 2, 2, 2], n_conv_per_stage_decoder=[2, 2, 2], conv_bias=True,
                norm_op="torch.nn.modules.instancenorm.InstanceNorm2d",
                norm_op_kwargs={"eps": 1e-05, "affine": True}, dropout_op=None, dropout_op_kwargs=None,
                nonlin="torch.nn.LeakyReLU", nonlin_kwargs={"inplace": True}, deep_supervision=False)

    def __init__(self, checkpoint=None):
        super().__init__()
        _add_repo()
        import dinounet_training as dt
        path = _checkpoint(checkpoint) if checkpoint is not None else None
        original = dt.load_dinov3_model
        if path is None:  # never fall back to an internet download
            dt.load_dinov3_model = lambda name, p=None: dt.DINOv3_MODEL_FACTORIES[name](pretrained=False)
        try:
            self.net = dt.DinoUNet(network_config={"architecture": dict(self.ARCH)}, input_channels=3,
                                   num_classes=1, dinov3_pretrained_path=path or "", dinov3_model_name="dinounet_s")
        finally:
            dt.load_dinov3_model = original
        _finalize_backbone(self.frozen_backbone(), path is not None)
        self._force_fp32_backbone()

    def _force_fp32_backbone(self):
        """The official adapter runs the frozen backbone under torch.autocast("cuda", bfloat16).
        The benchmark protocol is FP32 without AMP, so that call is re-entered with autocast disabled."""
        backbone = self.frozen_backbone()
        original = backbone.get_intermediate_layers

        def fp32_intermediate_layers(x, *args, **kwargs):
            with torch.autocast(device_type="cuda", enabled=False):
                return original(x.float(), *args, **kwargs)

        backbone.get_intermediate_layers = fp32_intermediate_layers

    def frozen_backbone(self):
        return self.net.encoder.dinov3_adapter.backbone

    def forward(self, x):
        h, w = x.shape[-2:]
        if h % 32 or w % 32:
            raise ValueError("dinounet_s needs input sides divisible by 32")
        return self.net(x.repeat(1, 3, 1, 1))


def build(architecture, checkpoint=None):
    """checkpoint=None rebuilds the architecture only (prediction loads the trained state afterwards)."""
    if architecture == "dinov3_linear":
        return DinoV3Linear(checkpoint)
    if architecture == "dinounet_s":
        return DinoUNetS(checkpoint)
    raise ValueError(f"Unknown DINOv3 architecture: {architecture}")
