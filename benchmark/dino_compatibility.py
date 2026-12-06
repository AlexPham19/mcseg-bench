"""Memory-layout compatibility for the pinned published attention extension.

The CUDA backward kernel requires contiguous incoming gradients. Materializing
that layout changes neither gradient values nor the model's forward operation.
Vendor source remains untouched; this explicit adapter is source-snapshotted.
"""

import importlib


def install_contiguous_attention_backward():
    """Install once, retaining all upstream AMP and differentiation decorators."""
    module = importlib.import_module(
        "dinounet.dinov3.eval.segmentation.models.utils.ms_deform_attn"
    )
    function = module.MSDeformAttnFunction
    original = function.backward
    if getattr(original, "_mcseg_contiguous_gradient", False):
        return

    def backward(context, gradient):
        return original(context, gradient.contiguous())

    backward._mcseg_contiguous_gradient = True
    function.backward = staticmethod(backward)
