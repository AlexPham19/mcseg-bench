"""Plain U-Net and pretrained encoder adapters for native tile segmentation."""

import importlib
import subprocess
import sys
import types
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from data import load_module, sha256


class ConvBlock(nn.Sequential):
    def __init__(self, inputs, outputs):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs),
            nn.ReLU(),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs),
            nn.ReLU(),
        )


class PlainUNet(nn.Module):
    """The existing project's plain U-Net with base width 24."""

    def __init__(self):
        super().__init__()
        widths = (24, 48, 96, 192, 384)
        self.enc = nn.ModuleList(ConvBlock(a, b) for a, b in zip((1, *widths[:3]), widths[:4]))
        self.bottom = ConvBlock(widths[3], widths[4])
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(widths[i + 1], widths[i], 2, 2) for i in reversed(range(4))
        )
        self.dec = nn.ModuleList(ConvBlock(2 * w, w) for w in reversed(widths[:4]))
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, image):
        skips = []
        for layer in self.enc:
            image = layer(image)
            skips.append(image)
            image = F.max_pool2d(image, 2)
        image = self.bottom(image)
        for up, layer, skip in zip(self.up, self.dec, reversed(skips), strict=True):
            image = layer(torch.cat((up(image), skip), dim=1))
        return self.head(image)


class RGBInput(nn.Module):
    def __init__(self, imagenet):
        super().__init__()
        mean = [0.485, 0.456, 0.406] if imagenet else [0.0] * 3
        std = [0.229, 0.224, 0.225] if imagenet else [1.0] * 3
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, image):
        return (image.expand(-1, 3, -1, -1) - self.mean) / self.std


class EncoderSegmenter(nn.Module):
    frozen_prefixes = ("encoder.",)

    def __init__(self, encoder, features, channels, *, imagenet):
        super().__init__()
        self.encoder = encoder.requires_grad_(False).eval()
        self.features = features
        self.rgb = RGBInput(imagenet)
        self.projection = nn.Conv2d(channels, 96, 1)
        self.decode = nn.ModuleList((
            ConvBlock(96, 64), ConvBlock(64, 48), ConvBlock(48, 32),
        ))
        self.native = ConvBlock(1, 16)
        self.head = nn.Sequential(ConvBlock(48, 16), nn.Conv2d(16, 1, 1))

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, image):
        height, width = image.shape[-2:]
        with torch.no_grad():
            features = self.features(self.encoder, self.rgb(image))
        decoded = F.interpolate(self.projection(features), size=(height // 16, width // 16),
                                mode="bilinear", align_corners=False)
        for layer in self.decode:
            decoded = layer(F.interpolate(decoded, scale_factor=2, mode="bilinear", align_corners=False))
        decoded = F.interpolate(decoded, size=(height, width), mode="bilinear", align_corners=False)
        return self.head(torch.cat((decoded, self.native(image)), dim=1))


class NativeDinoUNet(nn.Module):
    # The published decoder also registers the encoder as a child.
    frozen_prefixes = (
        "network.encoder.dinov3_adapter.backbone.",
        "network.decoder.encoder.dinov3_adapter.backbone.",
    )

    def __init__(self, network):
        super().__init__()
        self.network = network
        self.rgb = RGBInput(imagenet=True)
        self.backbone.requires_grad_(False).eval()

    @property
    def backbone(self):
        return self.network.encoder.dinov3_adapter.backbone

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, image):
        return self.network(self.rgb(image))


def foundation_weights(config, model):
    entry = config["models"][model]
    return config["models"][entry["weights_from"]] if "weights_from" in entry else entry


def weight_metadata(config, model, resolve):
    spec = config["models"][model]
    weight = foundation_weights(config, model)
    exposure = spec.get("exposure", weight["exposure"])
    if isinstance(exposure, str):
        exposure = dict.fromkeys(("Expert A", "Expert B", "INbreast293"), exposure)
    if (set(exposure) != {"Expert A", "Expert B", "INbreast293"}
            or set(exposure.values()) - {"csaw_train_only", "unverified", "no_known_overlap", "confirmed_overlap"}):
        raise ValueError("Invalid pretraining exposure declaration")
    result = {"source": spec["source"], "weights_source": weight["source"], "exposure": exposure}
    if "weights" in weight:
        path = resolve(weight["weights"])
        digest = sha256(path)
        if ("sha256" in weight and digest != weight["sha256"]
                or not digest.startswith(weight.get("sha_prefix", ""))):
            raise ValueError(f"Unexpected initialization checkpoint for {model}")
        result.update(weights=path.name, sha256=digest)
    return result


def source_metadata(repo, entry, expected_commit=None):
    metadata = {"entry_sha256": sha256(repo / entry)}
    if (repo / ".git").exists():
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if expected_commit and commit != expected_commit:
            raise ValueError(f"Unexpected revision for {repo.name}")
        if subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
            raise ValueError(f"Tracked vendor files changed in {repo.name}")
        metadata["commit"] = commit
    elif expected_commit:
        metadata["expected_commit"] = expected_commit
    return metadata


def dino_features(encoder, image):
    tokens = encoder.forward_features(image)["x_norm_patchtokens"]
    return tokens.transpose(1, 2).reshape(image.shape[0], -1, image.shape[-2] // 16, image.shape[-1] // 16)


def efficient_features(encoder, image):
    return encoder.extract_features(image)


def swin_features(encoder, image):
    return encoder.norm(encoder.features(image)).permute(0, 3, 1, 2).contiguous()


def forward_encoder(encoder, image):
    return encoder(image)


def load_b5(repo, weight):
    # Match the exact encoder class used to extract the Mammo-CLIP pilot weights.
    namespace = "_mcseg_mammo_vision"
    package = types.ModuleType(namespace)
    package.__path__ = [str(repo / "src/codebase/breastclip/model/modules")]
    sys.modules[namespace] = package
    module = importlib.import_module(f"{namespace}.efficientnet_custom")
    encoder = module.EfficientNet.from_name("efficientnet-b5", in_channels=3, image_size=None)
    state = torch.load(weight, map_location="cpu", weights_only=True)
    state = {key: value for key, value in state.items() if key not in {"_fc.weight", "_fc.bias"}}
    encoder.load_state_dict(state, strict=True)
    return encoder


def load_medsam(repo, weight, patch):
    sys.path.insert(0, str(repo))
    package = importlib.import_module("segment_anything")
    if repo.resolve() not in Path(package.__file__).resolve().parents:
        raise RuntimeError("MedSAM encoder must come from the configured MedSAM repository")
    # Use a strict weights-only load independently of the upstream builder's torch.load defaults.
    sam = package.sam_model_registry["vit_b"](checkpoint=None)
    sam.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
    encoder = sam.image_encoder
    pos = encoder.pos_embed.detach().permute(0, 3, 1, 2)
    resized = F.interpolate(pos, (patch // 16, patch // 16), mode="bicubic", align_corners=False)
    encoder.pos_embed = nn.Parameter(resized.permute(0, 2, 3, 1).contiguous(), requires_grad=False)
    encoder.img_size = patch
    return encoder


def load_dinounet(repo, compatibility, weight, name):
    sys.path.insert(0, str(repo))
    if compatibility is not None:
        load_module("_mcseg_dino_compat", compatibility).install_contiguous_attention_backward()
    module = load_module("_mcseg_dinounet", repo / "dinounet_training.py")
    network = module.DinoUNet(
        input_channels=3, num_classes=1, dinov3_pretrained_path=str(weight),
        dinov3_model_name=name, n_stages=4, features_per_stage=[32, 64, 128, 256],
        conv_op=nn.Conv2d, kernel_sizes=[[3, 3]] * 4, strides=[[2, 2]] * 4,
        n_conv_per_stage=[2] * 4, n_conv_per_stage_decoder=[2] * 3,
        conv_bias=True, norm_op=nn.InstanceNorm2d, norm_op_kwargs={"eps": 1e-5, "affine": True},
        nonlin=nn.LeakyReLU, nonlin_kwargs={"negative_slope": 0.01, "inplace": True},
        deep_supervision=False,
    )
    return NativeDinoUNet(network)


def build_model(config, name, resolve, seed, device):
    spec = config["models"][name]
    paths = config["paths"]
    if name in {"frunet", "swinunet"}:
        from official_adapters import load_fr, load_swin
        torch.manual_seed(seed)
        if name == "frunet":
            model, weights = load_fr(resolve(paths["frunet_repo"]))
            src_url = "https://github.com/lseventeen/FR-UNet"
            init_desc = "official He initialization; scratch"
        else:
            model, weights = load_swin(resolve(paths["swinunet_repo"]), resolve(spec["weights"]))
            src_url = "https://github.com/HuCaoFighting/Swin-Unet"
            init_desc = "author Swin-T symmetric pretraining"
        provenance = {
            "source": src_url,
            "initialization": init_desc,
            "weights": weights,
            "full_network_finetuned": True,
            "parameters": sum(p.numel() for p in model.parameters()),
            "exposure": {cohort: spec.get("exposure", "unverified") for cohort in ("Expert A", "Expert B", "INbreast293")},
        }
        return model.to(device), provenance

    provenance = weight_metadata(config, name, resolve)
    torch.manual_seed(seed)
    if name == "unet":
        return PlainUNet().to(device), provenance
    if name == "nnunet2d":
        import importlib.metadata
        import inspect
        from dynamic_network_architectures.architectures.unet import PlainConvUNet
        stages = 7
        features_per_stage = [32, 64, 128, 256, 512, 512, 512]
        model = PlainConvUNet(
            input_channels=1, n_stages=stages, features_per_stage=features_per_stage,
            conv_op=nn.Conv2d, kernel_sizes=[[3, 3]] * stages,
            strides=[[1, 1]] + [[2, 2]] * (stages - 1),
            n_conv_per_stage=[2] * stages, num_classes=1,
            n_conv_per_stage_decoder=[2] * (stages - 1), conv_bias=True,
            norm_op=nn.InstanceNorm2d, norm_op_kwargs={"eps": 1e-5, "affine": True},
            nonlin=nn.LeakyReLU, nonlin_kwargs={"negative_slope": 0.01, "inplace": True},
            deep_supervision=False,
        )
        model.apply(model.initialize)
        provenance.update(implementation={
            "class": "dynamic_network_architectures.architectures.unet.PlainConvUNet",
            "package_version": importlib.metadata.version("dynamic-network-architectures"),
            "source_sha256": sha256(Path(inspect.getfile(PlainConvUNet))),
            "stages": stages, "features_per_stage": features_per_stage,
            "parameters": sum(p.numel() for p in model.parameters()),
        })
        return model.to(device), provenance
    weight = resolve(foundation_weights(config, name)["weights"])
    rgb_imagenet = True
    if name.startswith("dinov3_"):
        repo = resolve(paths["dinov3_repo"])
        provenance["implementation"] = source_metadata(repo, "hubconf.py", spec.get("commit"))
        if name == "dinov3_7b":
            import sys
            sys.path.insert(0, str(repo))
            from dinov3.hub.backbones import dinov3_vit7b16
            encoder = dinov3_vit7b16(pretrained=False)
        else:
            encoder = torch.hub.load(str(repo), spec["entry"], source="local", pretrained=False)
        state = torch.load(weight, map_location="cpu", weights_only=True, mmap=name == "dinov3_7b")
        encoder.load_state_dict(state, strict=True, assign=name == "dinov3_7b")
        del state
        features, channels = dino_features, encoder.embed_dim
    elif name in {"dinounet_b", "dinounet_l", "dinounet_s"}:
        repo = resolve(paths["dinounet_repo"])
        provenance["implementation"] = source_metadata(repo, "dinounet_training.py", spec.get("commit"))
        compatibility = resolve(paths["dinounet_compatibility"]) if paths["dinounet_compatibility"] else None
        if compatibility:
            provenance["compatibility_sha256"] = sha256(compatibility)
        return load_dinounet(repo, compatibility, weight, name).to(device), provenance
    elif name == "medsam_b":
        repo = resolve(paths["medsam_repo"])
        provenance["implementation"] = source_metadata(repo, "segment_anything/modeling/image_encoder.py", spec.get("commit"))
        encoder = load_medsam(repo, weight, config["recipe"]["patch"])
        features, channels, rgb_imagenet = forward_encoder, 256, False
    elif name in {"efficientnet_b5", "mammo_clip_b5"}:
        repo = resolve(paths["mammo_repo"])
        provenance["implementation"] = source_metadata(
            repo, "src/codebase/breastclip/model/modules/efficientnet_custom.py",
            config["models"]["mammo_clip_b5"].get("commit"),
        )
        encoder = load_b5(repo, weight)
        features, channels = efficient_features, encoder._bn1.num_features
    elif name == "swin_t":
        import torchvision

        encoder = torchvision.models.swin_t(weights=None)
        encoder.load_state_dict(torch.load(weight, map_location="cpu", weights_only=True), strict=True)
        features, channels = swin_features, encoder.head.in_features
        provenance["implementation"] = {"torchvision": torchvision.__version__}
    else:
        raise ValueError(f"Unknown benchmark model {name}")
    torch.manual_seed(seed)
    model = EncoderSegmenter(encoder, features, channels, imagenet=rgb_imagenet)
    return model.to(device), provenance


def model_state(model):
    prefixes = getattr(model, "frozen_prefixes", ())
    return {key: value for key, value in model.state_dict().items() if not key.startswith(prefixes)}


def restore_state(model, state):
    expected = model_state(model)
    if expected.keys() != state.keys():
        raise ValueError("Checkpoint keys differ from the expected trainable model state")
    model.load_state_dict({**model.state_dict(), **state}, strict=True)
