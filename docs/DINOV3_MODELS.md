# DINOv3 segmentation experiments (Dino U-Net ViT-S and DINOv3 linear)

## Model variants

- `dinov3_linear`: a frozen DINOv3 ViT-S/16 (LVD-1689M weights). Its final-layer normalized patch tokens (1/16 resolution) go through BatchNorm and a 1×1 convolution (a linear head), then bilinear upsampling to input size. 21,602,305 parameters, of which 1,153 are trainable. It measures how far frozen DINOv3 features alone go for microcalcifications.
- `dinounet_s`: the official [Dino U-Net](https://github.com/yifangao112/DinoUNet), ViT-S variant. A frozen DINOv3 ViT-S/16 feeds a trainable adapter, a fidelity-aware projection and a U-Net decoder. It uses the 2D nnU-Net-style decoder settings of that repository (4 stages, features 32/64/128/256, instance norm, LeakyReLU, no deep supervision). 27,795,873 parameters, of which 6,194,721 are trainable.

Both models:
- repeat the normalized grayscale patch into three channels
- keep the **shared benchmark normalization** rather than the ImageNet-style pretraining normalization (the same choice as the EfficientNet-B5 variants)
- return one-channel logits at input resolution
- keep the DINOv3 backbone **frozen and in eval mode**: its weights are unchanged by training (checked by the unit tests)

Deviation from the official Dino U-Net code: the upstream adapter computes frozen backbone features under `torch.autocast("cuda", bfloat16)`. Here that call runs in **FP32**, to follow the benchmark's FP32 / no-AMP protocol. Report this.

## Installation

Run from the repository root with Python 3.10+, a CUDA GPU and a CUDA-compatible PyTorch build:

```bash
python -m pip install -r requirements-train.txt
git clone https://github.com/yifangao112/DinoUNet ../DinoUNet
python -m pip install -r ../DinoUNet/requirements.txt
# compile the MultiScaleDeformableAttention CUDA op (needs nvcc matching torch.version.cuda; run on a GPU node)
(cd ../DinoUNet/dinounet/dinov3/eval/segmentation/models/utils/ops && python -m pip install --no-build-isolation .)
export DINOUNET_REPO=$(realpath ../DinoUNet)
# silences harmless path warnings printed by the nnU-Net package
export nnUNet_raw=/tmp/nnunet nnUNet_preprocessed=/tmp/nnunet nnUNet_results=/tmp/nnunet
python -m unittest discover -s tests -v      # DINOv3 tests run only when DINOUNET_REPO is set
```

Weights: request access to DINOv3 from Meta (see the [DINOv3 repository](https://github.com/facebookresearch/dinov3)) and download only `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` (about 85 MB). Its SHA-256 starts with `08c60483`. Put it at `weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`. **Don't commit it, and don't share the personal download links.** Weights are used under the DINOv3 License. The loader refuses missing or truncated files and never downloads weights by itself.

Data and manifests: same as every architecture. Use the prepared CSAW-S arrays and the organizer-approved working manifests for annotators 1 and 2 (identical train/dev rows). See `CSAW_S_PREPARATION.md` and `PROTOCOL.md`.

## Configuration

The same fixed recipe as the baseline and `EFFICIENTNET_B5.md`, with no DINO-specific changes:
- fold 1 / seed 42
- AdamW lr 0.001 (constant), weight decay 0.01
- 50 epochs × 128 steps, batch 4, 256×256 patches
- BCE + soft Dice loss
- flips, positive crop probability 0.5
- FP32
- normalization at percentiles 1/99.5
- inference batch 8, stride 128, Hann weighting
- checkpoint chosen by max dev foreground macro IoU at 0.5

Only the trainable parameters receive gradients; AdamW skips the frozen backbone.

**Determinism.** Training requests deterministic algorithms as for every model. Some CUDA kernels used by these models may have no deterministic implementation. In particular, `grid_sample` backward is used by Dino U-Net's deformable attention, and PyTorch then stops with an error. In that case add `--allow-nondeterministic-cuda`: it turns those errors into warnings, and the choice is saved as `deterministic_algorithms` in `training.json`. Coordinate this with the team and report it. The flag is off by default, so other architectures are unaffected.

## Train

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
DATA_ROOT=/path/to/CSAW-S-prepared
M1=/path/to/approved/fold_1_expert_annotator_1.csv
M2=/path/to/approved/fold_1_expert_annotator_2.csv
W=weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
python -m mcbench validate --manifest "$M1" --data-root "$DATA_ROOT"
python -m mcbench validate --manifest "$M2" --data-root "$DATA_ROOT"
```

Short end-to-end checks first:

```bash
python -m mcbench train --manifest "$M1" --data-root "$DATA_ROOT" --out runs/dinov3_linear_smoke --device cuda:0 --architecture dinov3_linear --pretrained-checkpoint "$W" --epochs 1 --steps 2
python -m mcbench train --manifest "$M1" --data-root "$DATA_ROOT" --out runs/dinounet_s_smoke    --device cuda:0 --architecture dinounet_s    --pretrained-checkpoint "$W" --epochs 1 --steps 2
```

Full runs, in new output directories:

```bash
python -m mcbench train --manifest "$M1" --data-root "$DATA_ROOT" --out runs/dinov3_linear --device cuda:0 --architecture dinov3_linear --pretrained-checkpoint "$W" --epochs 50 --steps 128 --batch 4 --patch 256 --seed 42 --lr 0.001
python -m mcbench train --manifest "$M1" --data-root "$DATA_ROOT" --out runs/dinounet_s    --device cuda:0 --architecture dinounet_s    --pretrained-checkpoint "$W" --epochs 50 --steps 128 --batch 4 --patch 256 --seed 42 --lr 0.001
```

## Predict, lock and evaluate

This is identical to `EFFICIENTNET_B5.md`, with `MODEL` set to `dinov3_linear` or `dinounet_s`. Prediction rebuilds the architecture from `model.pt` (which contains the frozen backbone), so it needs `DINOUNET_REPO` but not the DINOv3 checkpoint. Use the same trained weights for both annotators, finish all dev locks before opening expert results, and record infeasible CAD operating points as infeasible.

```bash
for MODEL in dinov3_linear dinounet_s; do
  for A in 1 2; do
    if [ "$A" = 1 ]; then M="$M1"; else M="$M2"; fi
    R="runs/${MODEL}_a${A}"
    python -m mcbench predict --manifest "$M" --data-root "$DATA_ROOT" --checkpoint "runs/$MODEL/model.pt" --split dev --out "$R/dev" --device cuda:0 || exit 1
    python -m mcbench lock --manifest "$M" --data-root "$DATA_ROOT" --pred "$R/dev" --out "$R/lock.json" || exit 1
  done
done
for MODEL in dinov3_linear dinounet_s; do
  for A in 1 2; do
    if [ "$A" = 1 ]; then M="$M1"; else M="$M2"; fi
    R="runs/${MODEL}_a${A}"
    python -m mcbench predict --manifest "$M" --data-root "$DATA_ROOT" --checkpoint "runs/$MODEL/model.pt" --split test --out "$R/test" --device cuda:0 || exit 1
    for OP in segmentation cad_fp0.5 cad_fp1 cad_fp2 cad_fp4 cad_fp8; do
      python -m mcbench evaluate --manifest "$M" --data-root "$DATA_ROOT" --pred "$R/test" --split test --lock "$R/lock.json" --op "$OP" --out "$R/${OP}.json"
    done
  done
done
```

`training.json` records:
- `architecture`, the DINOv3 checkpoint SHA-256 and `parameters` (total and trainable)
- `deterministic_algorithms`
- the full recipe

Keep these together with `model.pt`, the predictions, locks and results. Also record the Dino U-Net commit (`git -C $DINOUNET_REPO rev-parse HEAD`) and the GPU name.

## Verification and limitations

Tested on CPU with randomly initialized backbones and a test-only CPU stand-in for the CUDA op:
- the existing 13 benchmark tests plus the DINOv3 tests pass
- `mcbench train → predict → lock → evaluate` runs end to end for both architectures on small synthetic arrays
- the frozen backbone is bit-identical after an optimizer step
- prediction from a saved checkpoint reproduces the trained model's outputs
- the FP32 override holds under an outer bfloat16 autocast

**Not yet run:** real DINOv3 weights, a GPU (including CUDA determinism and memory at batch 4 / inference batch 8), real CSAW-S data and expert evaluation. The first GPU smoke test is the first real check.
