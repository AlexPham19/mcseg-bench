"""Official external repository adapters for FR-UNet and Swin-Unet under native-crop protocol."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import torch
import data


def load_fr(frunet_repo: Path):
    """Load official FR-UNet from https://github.com/lseventeen/FR-UNet without package-name collision."""
    pkg_dir = Path(frunet_repo) / "models"
    if not (pkg_dir / "__init__.py").is_file():
        raise FileNotFoundError(f"FR-UNet models/__init__.py not found at {pkg_dir}")
    spec = importlib.util.spec_from_file_location(
        "frunet_official", pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load FR-UNet from {pkg_dir}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    from frunet_official.fr_unet import FR_UNet
    return FR_UNet(), None


def load_swin(swinunet_repo: Path, pretrained_ckpt: Path):
    """Load official symmetric Swin-Unet (224x224 native window geometry) initialized from Swin-T weights."""
    repo = Path(swinunet_repo)
    ckpt = Path(pretrained_ckpt)
    if not (repo / "networks" / "vision_transformer.py").is_file():
        raise FileNotFoundError(f"Swin-Unet repository not found at {repo}")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Swin-T pretrained checkpoint not found at {ckpt}")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from networks.vision_transformer import SwinUnet
    from config import _C

    conf = _C.clone()
    conf.MODEL.SWIN.DEPTHS = [2, 2, 2, 2]
    conf.MODEL.SWIN.DECODER_DEPTHS = [2, 2, 2, 1]
    conf.MODEL.DROP_PATH_RATE = 0.2
    conf.MODEL.PRETRAIN_CKPT = str(ckpt)
    model = SwinUnet(conf, img_size=224, num_classes=1)

    pretrained = torch.load(ckpt, map_location="cpu", weights_only=True)["model"]
    sd = model.swin_unet.state_dict()
    named_params = dict(model.swin_unet.named_parameters())
    matched = [
        k for k, v in sd.items()
        if k.startswith(("layers.", "patch_embed."))
        and k in pretrained and v.shape == pretrained[k].shape and k in named_params
    ]
    expected = [k for k in named_params if k.startswith(("layers.", "patch_embed."))]
    coverage = len(matched) / len(expected)
    if coverage <= 0.95:
        raise ValueError(f"Insufficient Swin-T encoder weight coverage: {coverage:.3f}")
    model.load_from(conf)
    return model, {"encoder_coverage": coverage, "weights_sha256": data.sha256(ckpt)}
