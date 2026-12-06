"""Refit the DeepMiCa segmenter on one CSAW-S fold with common preprocessing (b)."""

import argparse
import os
from pathlib import Path
import random
import sys
from statistics import mean

import numpy as np
import torch

BENCH_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_DIR))
import bench
import data
import metrics
import metrics_report

SEED, EPOCHS, PATCH, BATCH = 420, 300, 256, 8


def tensor_input(images, device):
    return torch.from_numpy(np.ascontiguousarray(np.stack(images)[:, None], dtype=np.float32)).to(device)


def load_patch_bank(rows, cache):
    images, masks = [], []
    for row in rows:
        (img, truth, _), = data.csaw_cases([row], cache, sample_points=False)
        for y, x in np.unique(np.argwhere(truth) // PATCH, axis=0) * PATCH:
            patch = img[y:y + PATCH, x:x + PATCH]
            target = truth[y:y + PATCH, x:x + PATCH]
            pad = ((0, PATCH - patch.shape[0]), (0, PATCH - patch.shape[1]))
            images.append(np.pad(patch, pad).astype(np.float32) / 65535)
            masks.append(np.pad(target, pad))
    if not images or len(images) != len(masks):
        raise ValueError("Missing positive training patches")
    return images, masks


def predict_native(net, image, device):
    h, w = image.shape
    padded = np.pad(image, ((0, (-h) % PATCH), (0, (-w) % PATCH)))
    coords = [(y, x) for y in range(0, padded.shape[0], PATCH) for x in range(0, padded.shape[1], PATCH)]
    result = np.empty(padded.shape, np.float32)
    net.eval()
    with torch.inference_mode():
        for start in range(0, len(coords), BATCH):
            batch = coords[start:start + BATCH]
            tiles = tensor_input([padded[y:y + PATCH, x:x + PATCH] for y, x in batch], device)
            output = net(tiles).sigmoid().cpu().numpy()[:, 0]
            for (y, x), values in zip(batch, output, strict=True):
                result[y:y + PATCH, x:x + PATCH] = values
    return result[:h, :w]


def train_epoch(model, criterion, optimizer, images, masks, epoch, device):
    order = np.random.default_rng(np.random.SeedSequence([SEED, epoch, 922])).permutation(len(images))
    rng = random.Random(SEED + epoch)
    model.train()
    losses = []
    for start in range(0, len(order), BATCH):
        batch, labels = [], []
        for index in order[start:start + BATCH]:
            image, label = images[index], masks[index]
            for axis in (0, 1):
                if rng.random() > .5:
                    image, label = np.flip(image, axis), np.flip(label, axis)
            turns = rng.choice((-1, 0, 1))
            batch.append(np.rot90(image, turns))
            labels.append(np.rot90(label, turns))
        x, y = tensor_input(batch, device), tensor_input(labels, device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        if not torch.isfinite(loss).item():
            raise ValueError("DeepMiCa training loss is nonfinite")
        loss.backward()
        if any(p.grad is not None and not torch.isfinite(p.grad).all().item() for p in model.parameters()):
            raise ValueError("DeepMiCa gradient is nonfinite")
        optimizer.step()
        losses.extend([float(loss.detach())] * len(batch))
    return mean(losses)


def save_weights(path, payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=BENCH_DIR.parent / "pyproject.example.toml",
                        help="Path to benchmark TOML config")
    parser.add_argument("--deepmica-train-dir", type=Path, required=True,
                        help="Path to official DeepMiCa Step2_Segmentation/_03_Train directory (UNet.py, Losses.py)")
    parser.add_argument("--fold", type=int, choices=range(1, 6), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if hasattr(os, "umask"):
        os.umask(0o077)
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    b = bench.Benchmark(args.config)
    folds, _, hashes = b.splits()
    training, validation = folds[args.fold]
    _, device, _ = bench.runtime(args.device, SEED)
    vendor = args.deepmica_train_dir.resolve()
    architecture, loss_source = vendor / "UNet.py", vendor / "Losses.py"
    identity = {"model": "DeepMiCa", "fold": args.fold, "seed": SEED, "preprocessing": "b",
                "epochs": EPOCHS, "batch": BATCH, "validation_every": 10, "splits": hashes,
                "sources": {str(p): data.sha256(p) for p in (architecture, loss_source, Path(__file__))}}
    report = out / "validation-public.json"
    if report.exists():
        if data.load_json(report)["identity"] != identity:
            raise ValueError("Existing report has a different configuration")
        return
    model = data.load_module("_deepmica_unet", architecture).build_unet().to(device)
    loss = data.load_module("_deepmica_loss", loss_source).topk_CE()
    opt = torch.optim.SGD(model.parameters(), lr=.001, momentum=.99)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[100], gamma=.1)
    if args.smoke:
        shape = (PATCH, PATCH)
        truth = np.zeros(shape, dtype=bool)
        truth[120:123, 120:123] = True
        image = truth.astype(np.float32) * .6 + .2
        train_epoch(model, loss, opt, [image] * BATCH, [truth] * BATCH, 1, device)
        probabilities = predict_native(model, image[:239, :250], device)
        if probabilities.shape != (239, 250) or not np.isfinite(probabilities).all():
            raise ValueError("DeepMiCa native inference smoke failed")
        print("DeepMiCa fitting and native geometry smoke passed", flush=True)
        return
    latest, selected_file = out / "latest.pt", out / "best.pt"
    start, best = 0, None
    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("DeepMiCa resume identity differs")
        start, best = saved["epoch"], saved["best"]
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], device)
    cache = b.location("csaw_cache")
    images, masks = load_patch_bank(training, cache)
    val_cases = data.csaw_cases(validation, cache, sample_points=False)
    cutoffs = b.recipe["cutoffs"]
    print(f"DeepMiCa fold {args.fold}: {len(images)} fitting patches, {len(val_cases)} validation images", flush=True)
    for epoch in range(start + 1, EPOCHS + 1):
        epoch_loss = train_epoch(model, loss, opt, images, masks, epoch, device)
        scheduler.step()
        message = {"fold": args.fold, "epoch": epoch, "loss": epoch_loss}
        if epoch % 10 == 0:
            scores = metrics.validation_iou(val_cases, lambda image: predict_native(model, image, device), cutoffs)
            cutoff, iou = metrics.select_cutoff(cutoffs, scores)
            message["dev_iou"] = iou
            if best is None or iou > best["mean_iou"]:
                best = {"epoch": epoch, "mean_iou": iou, "cutoff": cutoff}
                save_weights(selected_file, {"identity": identity, "selection": best, "model": model.state_dict()})
        save_weights(latest, {"identity": identity, "model": model.state_dict(), "optimizer": opt.state_dict(),
                              "scheduler": scheduler.state_dict(), "epoch": epoch, "best": best,
                              "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device)})
        data.write_json(out / "status.json", message)
        print(message, flush=True)
    saved = torch.load(selected_file, map_location="cpu", weights_only=True)
    if saved["identity"] != identity or saved["selection"] != best:
        raise ValueError("Selected DeepMiCa checkpoint differs from the training record")
    model.load_state_dict(saved["model"])
    values = []
    for image, truth, _ in val_cases:
        mask = predict_native(model, image.astype(np.float32) / 65535, device) >= best["cutoff"]
        values.append(metrics.pixels(truth, mask) | metrics.dense_components(truth, mask))
    summary = metrics_report.summarize(metrics, values, external=False)
    if abs(summary["mean_iou"] - best["mean_iou"]) > 1e-10:
        raise ValueError("DeepMiCa validation score differs from checkpoint selection")
    data.write_json(report, {"identity": identity, "model": "DeepMiCa", "fold": args.fold, "seed": SEED,
                             "preprocessing": "b", "checkpoint_sha256": data.sha256(selected_file),
                             "epoch": best["epoch"], "cutoff": best["cutoff"], "metrics": summary,
                             "pixels": {k: sum(r[k] for r in values) for k in ("tp", "fp", "fn")}})


if __name__ == "__main__":
    main()
