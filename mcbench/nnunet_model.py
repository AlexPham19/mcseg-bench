"""
nnU-Net v2 network adapter for binary 2D grayscale segmentation.


Input contract
--------------
    images: float tensor [B, 1, H, W]
    The caller is responsible for supplying the benchmark-normalized input
    tensors. The network itself does not apply percentile normalization,
    resampling, intensity normalization, or sigmoid.

Output contract
---------------
    logits: float tensor [B, 1, H, W]
    Raw foreground logits at the network's output resolution.


Requirements
------------
    pip install nnunetv2

The nnU-Net v2 package and its dependencies must be installed in the Python
environment. A valid plans.json and dataset.json are required.
"""

from pathlib import Path
from typing import Optional, Union, Dict, Any
import json

import torch
import torch.nn as nn


PathLike = Union[str, Path]


def _read_json(path: PathLike) -> Dict[str, Any]:
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Required nnU-Net metadata file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def _extract_state_dict(checkpoint: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Extract a network state_dict from common nnU-Net/PyTorch checkpoint layouts."""
    if not isinstance(checkpoint, dict):
        raise TypeError("Checkpoint must be a dictionary.")

    # nnU-Net v2 checkpoints normally store the network weights under
    # 'network_weights'.
    for key in ("network_weights", "state_dict", "model_state_dict", "model"):
        value = checkpoint.get(key)
        if isinstance(value, dict):
            return value

    # Also accept a raw state_dict.
    if checkpoint and all(torch.is_tensor(value) for value in checkpoint.values()):
        return checkpoint

    raise KeyError(
        "Could not find network weights. Expected 'network_weights', "
        "'state_dict', 'model_state_dict', 'model', or a raw state_dict."
    )


class NNUNetV2Network(nn.Module):
    

    def __init__(self, network: nn.Module):
        super().__init__()
        self.network = network

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected [B, C, H, W], received {tuple(x.shape)}.")
        if x.shape[1] != 1:
            raise ValueError(
                f"This binary grayscale adapter expects one input channel; got {x.shape[1]}."
            )

        output = self.network(x)

        # Some nnU-Net architectures can return a list of outputs when deep
        # supervision is enabled. Use the highest-resolution output.
        if isinstance(output, (list, tuple)):
            if not output:
                raise RuntimeError("nnU-Net returned an empty output sequence.")
            output = output[0]

        if not torch.is_tensor(output) or output.ndim != 4:
            raise RuntimeError("nnU-Net network did not return a [B, C, H, W] tensor.")
        if output.shape[1] != 1:
            raise RuntimeError(
                f"Expected one foreground logit channel; network returned {output.shape[1]}."
            )
        return output


def build(
    plans_file: PathLike,
    dataset_json_file: PathLike,
    configuration: str = "2d",
    checkpoint: Optional[PathLike] = None,
    map_location: str = "cpu",
    strict: bool = True,
) -> NNUNetV2Network:
    

    try:
        from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
        from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    except ImportError as exc:
        raise ImportError(
            "nnU-Net v2 is required. Install it with `pip install nnunetv2` "
            "in the active Python environment."
        ) from exc

    plans = _read_json(plans_file)
    dataset_json = _read_json(dataset_json_file)

    plans_manager = PlansManager(plans)
    configuration_manager = plans_manager.get_configuration(configuration)
    label_manager = plans_manager.get_label_manager(dataset_json)

    # nnU-Net's architecture factory imports the configured network class and
    # instantiates it using the architecture arguments saved in the plans.
    num_input_channels = plans_manager.get_num_input_channels(
        configuration_manager, dataset_json
    )
    num_output_channels = label_manager.num_segmentation_heads

    if num_input_channels != 1:
        raise ValueError(
            f"The selected nnU-Net plans specify {num_input_channels} input "
            "channels, but this adapter requires exactly one."
        )
    if num_output_channels != 1:
        raise ValueError(
            f"The selected nnU-Net plans specify {num_output_channels} output "
            "heads, but binary foreground segmentation requires exactly one."
        )

    network = get_network_from_plans(
        configuration_manager.network_arch_class_name,
        configuration_manager.network_arch_init_kwargs,
        configuration_manager.network_arch_init_kwargs_req_import,
        num_input_channels,
        num_output_channels,
        allow_init=True,
        deep_supervision=False,
    )

    model = NNUNetV2Network(network)

    if checkpoint is not None:
        checkpoint_path = Path(checkpoint).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        try:
            saved = torch.load(checkpoint_path, map_location=map_location,
                               weights_only=False)
        except TypeError:  # Compatibility with older PyTorch versions
            saved = torch.load(checkpoint_path, map_location=map_location)

        state_dict = _extract_state_dict(saved)
        model.network.load_state_dict(state_dict, strict=strict)

    return model


if __name__ == "__main__":
    print(
        "nnU-Net v2 adapter module. Call build(plans_file, dataset_json_file, "
        "configuration='2d', checkpoint=...) after nnU-Net planning/training."
    )
