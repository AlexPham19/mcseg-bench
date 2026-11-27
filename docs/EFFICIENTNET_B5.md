# EfficientNet-B5 segmentation experiments

## Model variants

- `b5_imagenet`: EfficientNet-PyTorch B5 with standard ImageNet pretrained weights (downloaded automatically by the library).
- `b5_mammoclip`: same B5 architecture with the image encoder from the released Mammo-CLIP checkpoint `b5-model-best-epoch-7.tar`. The checkpoint configuration names `tf_efficientnet_b5_ns-detect`; all 852 encoder state entries matched the installed implementation. Text encoder, projection and classifier are unused.

Both repeat the normalized grayscale patch into three channels, use dynamic padding, identical trainable U-Net-style decoders and return one-channel logits at input resolution. Both have 31,248,737 parameters. Shared benchmark normalization is retained, rather than the original pretraining-specific normalization. This compares the released initialization recipes, not solely the effect of mammography data: their upstream training histories may differ.

## Installation and data

Run from the repository root with Python 3.10+ and a CUDA-compatible PyTorch build:

```bash
python -m pip install -r requirements-train.txt
python -m unittest discover -s tests -v
python -m mcbench train --help
```

Download the B5 checkpoint from the [official Mammo-CLIP repository](https://github.com/batmanlab/Mammo-CLIP), which links to [released checkpoints](https://huggingface.co/shawn24/Mammo-CLIP/tree/main/Pre-trained-checkpoints). Put it at `weights/b5-model-best-epoch-7.tar`. Do not extract it or commit it. The loader uses `weights_only=False` for this trusted-source checkpoint; untrusted pickle files can execute arbitrary code. Record checkpoint hashes and environment versions.

Use the prepared CSAW-S arrays and registered splits. Keep source manifests unchanged. The organizer must audit reference completeness, linkage and geometry and explicitly approve reference status before producing separate working manifests with `dense_verified` for eligible rows. Structural validation alone does not establish reference quality. Use separate frozen combined manifests for expert annotators 1 and 2, with identical train/dev rows; never tune on expert references. Unknown expert labels are skipped by the evaluator, so confirm their appropriate status too. See `CSAW_S_PREPARATION.md` and `PROTOCOL.md`.

## Proposed fixed configuration

| Setting | Value |
|---|---|
| Fold / model seed | 1 / 42 |
| Train / dev / expert images | 193 / 44 / 26 per annotator |
| Optimizer | AdamW, betas (0.9, 0.999), eps 1e-8, weight decay 0.01, AMSGrad false |
| LR | constant 0.001 |
| Epochs / steps per epoch | 50 / 128 (6,400 updates) |
| Batch / patch | 4 / 256 x 256 |
| Loss | BCE-with-logits + soft Dice (1:1, smoothing 1) |
| Augmentation | independent horizontal/vertical flips, probability 0.5 each |
| Positive crop probability | 0.5 when foreground exists |
| Precision / gradient accumulation | FP32 / 1 |
| Normalization | whole-image positive intensity percentiles 1 and 99.5, clipped to [0,1] |
| Inference | batch 8, stride 128, Hann-weighted averaging |
| Checkpoint selection | max dev foreground macro IoU at threshold 0.5, earliest tie |

Optional matched LR sensitivity experiment: 0.0001 for both variants, separate run directories, dev-only selection. The hyperparameters are proposed, not optimized. Fold 1 is the initial experiment; confirm final required folds/seeds with the team and report all required runs.

## Train

Example Bash variables: replace paths with the organizer-approved local paths (these filenames are placeholders). The original benchmark enables deterministic algorithms; set the CUDA BLAS workspace configuration before launching Python.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
DATA_ROOT=/path/to/CSAW-S-prepared
M1=/path/to/approved/fold_1_expert_annotator_1.csv
M2=/path/to/approved/fold_1_expert_annotator_2.csv
WEIGHTS=weights/b5-model-best-epoch-7.tar
python -m mcbench validate --manifest "$M1" --data-root "$DATA_ROOT"
python -m mcbench validate --manifest "$M2" --data-root "$DATA_ROOT"
```

First run short end-to-end checks (still evaluates the full development cohort):

```bash
python -m mcbench train --manifest "$M1" --data-root "$DATA_ROOT" --out runs/b5_imagenet_smoke --device cuda:0 --architecture b5_imagenet --epochs 1 --steps 2
python -m mcbench train --manifest "$M1" --data-root "$DATA_ROOT" --out runs/b5_mammoclip_smoke --device cuda:0 --architecture b5_mammoclip --pretrained-checkpoint "$WEIGHTS" --epochs 1 --steps 2
```

Full runs, using new output directories:

```bash
python -m mcbench train --manifest "$M1" --data-root "$DATA_ROOT" --out runs/b5_imagenet --device cuda:0 --architecture b5_imagenet --epochs 50 --steps 128 --batch 4 --patch 256 --seed 42 --lr 0.001
python -m mcbench train --manifest "$M1" --data-root "$DATA_ROOT" --out runs/b5_mammoclip --device cuda:0 --architecture b5_mammoclip --pretrained-checkpoint "$WEIGHTS" --epochs 50 --steps 128 --batch 4 --patch 256 --seed 42 --lr 0.001
```

## Predict, lock and evaluate

Use the same trained weights for both annotators. Before opening expert results, complete all development locks. Each lock binds the full manifest hash. Prediction reconstructs the architecture from `model.pt`, without requiring the original pretrained checkpoint.

```bash
for MODEL in b5_imagenet b5_mammoclip; do
  for A in 1 2; do
    if [ "$A" = 1 ]; then M="$M1"; else M="$M2"; fi
    R="runs/${MODEL}_a${A}"
    python -m mcbench predict --manifest "$M" --data-root "$DATA_ROOT" --checkpoint "runs/$MODEL/model.pt" --split dev --out "$R/dev" --device cuda:0 || exit 1
    python -m mcbench lock --manifest "$M" --data-root "$DATA_ROOT" --pred "$R/dev" --out "$R/lock.json" || exit 1
  done
done
```

After all locks are frozen:

```bash
for MODEL in b5_imagenet b5_mammoclip; do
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

If a CAD operating point is infeasible on development, record it as infeasible; do not tune a replacement on test. Investigate any other errors. Report foreground macro IoU, available segmentation metrics, component recall and FP/image at locked operating points, and group-bootstrap confidence intervals as emitted by the benchmark. Keep `training.json`, `model.pt`, prediction metadata and arrays, frozen manifests, locks, results, environment and source revision. Do not commit patient data or weights.

## Verification and limitations

Local Windows tests: Python 3.11.2, PyTorch 2.5.1+cu121, RTX 3050 4 GiB. CPU forward test returned `[1,1,256,256]`; both pretrained initializations succeeded; all 13 original benchmark unit tests passed after integration. Synthetic FP32 forward/backward/AdamW tests of the shared randomly initialized architecture passed for batch 1 (610.42 MiB peak allocated) and batch 4 (1843.14 MiB). The local fold-1 manifest passed structural validation but all 237 entries remained `unknown` at handoff. No real-data training, deterministic end-to-end training, inference batch-8 memory test or expert evaluation has been completed. If deterministic CUDA or memory errors occur, coordinate and document any common recipe change before full experiments. The original release checksum list will flag intentionally modified source files; do not present the modified branch as the unmodified release.
