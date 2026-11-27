"""Software checks for the DINOv3-based architectures (random backbone, no checkpoint or data needed).

Skipped unless DINOUNET_REPO points to a clone of https://github.com/yifangao112/DinoUNet with its
requirements installed; dinounet_s additionally needs the compiled MultiScaleDeformableAttention op.
"""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # CI installs only requirements.txt
    torch = None

REPO = Path(os.environ.get("DINOUNET_REPO", "")).expanduser()
HAVE_REPO = torch is not None and bool(os.environ.get("DINOUNET_REPO")) and (REPO / "dinounet").is_dir()
HAVE_MSDA = importlib.util.find_spec("MultiScaleDeformableAttention") is not None


def _checks(test, architecture):
    from mcbench.baseline import make_model
    torch.manual_seed(0)
    model = make_model(architecture=architecture)
    backbone = model.frozen_backbone()
    test.assertTrue(all(not p.requires_grad for p in backbone.parameters()))
    test.assertTrue(any(p.requires_grad for p in model.parameters()))
    model.train()
    test.assertFalse(backbone.training, "frozen backbone must stay in eval mode")
    x = torch.rand(2, 1, 256, 256)
    out = model(x)
    test.assertEqual(tuple(out.shape), (2, 1, 256, 256))
    test.assertTrue(torch.isfinite(out).all())
    before = {k: v.clone() for k, v in backbone.state_dict().items()}
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-3, weight_decay=0.01)
    torch.nn.functional.binary_cross_entropy_with_logits(out, (x > 0.9).float()).backward()
    opt.step()
    for k, v in backbone.state_dict().items():
        test.assertTrue(torch.equal(v, before[k]), f"backbone tensor changed: {k}")
    with tempfile.TemporaryDirectory() as tmp:  # prediction rebuilds the architecture and loads the state
        path = Path(tmp) / "m.pt"
        torch.save(dict(state=model.state_dict()), path)
        rebuilt = make_model(architecture=architecture)
        rebuilt.load_state_dict(torch.load(path, weights_only=True)["state"])
        model.eval(), rebuilt.eval()
        with torch.no_grad():
            test.assertTrue(torch.allclose(model(x), rebuilt(x), atol=1e-5))


@unittest.skipUnless(HAVE_REPO, "set DINOUNET_REPO to a Dino U-Net clone to run")
class DinoV3ModelTests(unittest.TestCase):
    def test_dinov3_linear_contract_frozen_backbone_and_reload(self):
        _checks(self, "dinov3_linear")

    @unittest.skipUnless(HAVE_MSDA, "MultiScaleDeformableAttention op not compiled")
    def test_dinounet_s_contract_frozen_backbone_and_reload(self):
        _checks(self, "dinounet_s")

    @unittest.skipUnless(HAVE_MSDA, "MultiScaleDeformableAttention op not compiled")
    def test_dinounet_s_backbone_forced_to_fp32(self):
        from mcbench.baseline import make_model
        model = make_model(architecture="dinounet_s")
        self.assertEqual(model.frozen_backbone().get_intermediate_layers.__name__, "fp32_intermediate_layers")

    def test_incomplete_checkpoint_is_rejected(self):
        from mcbench.dinov3_models import build
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "dinov3.pth"
            stub.write_bytes(b"not a checkpoint")
            with self.assertRaises(ValueError):
                build("dinov3_linear", stub)

    def test_parameter_counts(self):
        from mcbench.baseline import make_model
        model = make_model(architecture="dinov3_linear")
        self.assertEqual(sum(p.numel() for p in model.frozen_backbone().parameters()), 21_601_152)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 1_153)


if __name__ == "__main__":
    unittest.main()
