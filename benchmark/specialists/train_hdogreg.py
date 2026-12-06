"""Train a fresh HDoGReg FPN on pinned CSAW-S fold 1, then test on INbreast293."""

import argparse
import os
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from scipy import ndimage

BENCH_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH_DIR))
import bench
import data
import metrics
import metrics_report

OUT = Path(__file__).resolve().parent
UPSTREAM_RUN = Path(os.environ.get("HDOGREG_UPSTREAM_DIR", "inputs/hdogreg"))

SEED = 420
PATCH = 320
EPOCHS = 40
BATCH = 8
THRESHOLDS = (0.000316227766, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5)
PREPROCESSING = {"tag": "b", "name": "E220 historical image-only percentile normalization",
                 "fpn_input": "normalized 16-bit image reduced to 8-bit, then mapped to [-1,1]"}


def runtime(device_name):
    adapter = data.load_module("_official_hdogreg_adapter", UPSTREAM_RUN / "src/run.py")
    torch = adapter.environment()
    import segmentation_models_pytorch as smp

    device = torch.device(device_name)
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        total = torch.cuda.get_device_properties(device).total_memory
        cap = min(total, int(float(os.environ.get("HDOGREG_VRAM_GIB", "12")) * 1024**3))
        torch.cuda.set_per_process_memory_fraction(cap / total, device)
    model = smp.FPN(encoder_name="inceptionv4", encoder_weights=None, classes=1,
                    activation="sigmoid", in_channels=1).to(device)
    return adapter, torch, device, model


def proximity(mask):
    if not mask.any():
        return np.zeros(mask.shape, np.float32)
    distance = ndimage.distance_transform_edt(~mask)
    return (np.expm1(np.maximum(1 - distance / 10, 0)) / np.expm1(1)).astype(np.float32)


def patch_bank(b, rows, count, seed, path):
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["ids"].tolist() != [row["image_id"] for row in rows]:
                raise ValueError("Patch bank membership differs from the pinned split")
            return saved["images"], saved["masks"]
    rng = np.random.default_rng(seed)
    images = np.empty((len(rows) * count, PATCH, PATCH), np.uint8)
    masks = np.empty_like(images, dtype=bool)
    cache = b.location("csaw_cache")
    for i, row in enumerate(rows):
        (image, gt, _), = data.csaw_cases([row], cache, sample_points=False)
        if min(image.shape) < PATCH:
            raise ValueError("CSAW image is smaller than the registered patch")
        calcifications = np.argwhere(gt)
        tissue = np.argwhere(image[::16, ::16] > 2048) * 16
        if not len(tissue):
            tissue = np.array([np.array(image.shape) // 2])
        for j in range(count):
            centers = calcifications if len(calcifications) and j < count // 2 else tissue
            y, x = centers[rng.integers(len(centers))]
            if len(calcifications) and j < count // 2:
                y, x = (np.array([y, x]) + rng.integers(-64, 65, size=2)).tolist()
            y = int(np.clip(y - PATCH // 2, 0, image.shape[0] - PATCH))
            x = int(np.clip(x - PATCH // 2, 0, image.shape[1] - PATCH))
            images[i * count + j] = image[y:y + PATCH, x:x + PATCH] >> 8
            masks[i * count + j] = gt[y:y + PATCH, x:x + PATCH]
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, images=images, masks=masks, ids=[row["image_id"] for row in rows])
    temp.replace(path)
    return images, masks


class Patches:
    def __init__(self, images, masks, augment=False):
        self.images = images
        self.masks = masks
        self.augment = augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image, mask = self.images[index].astype(np.float32) / 255, self.masks[index]
        if self.augment:
            if np.random.random() < .5:
                image, mask = image[:, ::-1], mask[:, ::-1]
            image = np.clip(image * np.random.uniform(.88, 1.12) + np.random.uniform(-.05, .05), 0, 1)
        return np.ascontiguousarray((2 * image - 1)[None]), proximity(mask)[None]


def atomic_torch_save(torch, obj, path):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def train(b, train_rows, val_rows, split_hashes, device_name, fold=1):
    identity = dict(
        model="HDoGReg", image_preprocessing=PREPROCESSING, inception_initialization="random",
        fold=fold, seed=SEED, epochs=EPOCHS, batch=BATCH, patch=PATCH, split_hashes=split_hashes,
        train_images=len(train_rows), validation_images=len(val_rows), label_radius=10,
        label_decay=1, lr=.0001, source_sha256=data.sha256(__file__),
    )
    latest = OUT / "latest.pt"
    selected = OUT / "best_csaw.pt"
    finished = OUT / "train_complete_public.json"
    if finished.exists():
        done = data.load_json(finished)
        if done["identity"] != identity:
            raise ValueError("Completed training has different provenance")
        data.verify_file(selected, done["selected_sha256"])
        return
    _, torch, device, model = runtime(device_name)
    train_data = Patches(*patch_bank(b, train_rows, 16, SEED, OUT / "train_patches_private.npz"), augment=True)
    val_data = Patches(*patch_bank(b, val_rows, 8, SEED + 1, OUT / "val_patches_private.npz"))
    optimizer = torch.optim.Adam(model.parameters(), lr=.0001)
    start, best_loss, best_epoch = 0, float("inf"), 0
    if latest.exists():
        state = torch.load(latest, map_location=device, weights_only=True)
        if state["identity"] != identity:
            raise ValueError("Resumed training has different provenance")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best_loss, best_epoch = state["epoch"], state["best_loss"], state["best_epoch"]
        del state
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def epoch_loss(loader, learning):
        model.train(learning)
        losses = []
        with torch.set_grad_enabled(learning):
            for image, target in loader:
                image, target = image.to(device), target.to(device)
                if learning:
                    optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    pred = model(image)
                pred = pred.float()
                if pred.shape != target.shape:
                    raise ValueError("FPN and proximity map shapes differ")
                loss = 1 - (2 * (pred * target).sum() + 1) / (pred.sum() + target.sum() + 1)
                if not loss.isfinite():
                    raise ValueError("Nonfinite FPN loss")
                if learning:
                    loss.backward()
                    optimizer.step()
                losses.append(float(loss.detach()))
        return mean(losses)

    val_loader = torch.utils.data.DataLoader(val_data, batch_size=BATCH, num_workers=2)
    for epoch in range(start + 1, EPOCHS + 1):
        generator = torch.Generator().manual_seed(SEED + epoch)
        train_loader = torch.utils.data.DataLoader(train_data, batch_size=BATCH, shuffle=True,
            generator=generator, num_workers=4, drop_last=True)
        tl, vl = epoch_loss(train_loader, True), epoch_loss(val_loader, False)
        if vl < best_loss:
            best_loss, best_epoch = vl, epoch
            atomic_torch_save(torch, dict(model=model.state_dict(), epoch=epoch, identity=identity), selected)
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                     best_loss=best_loss, best_epoch=best_epoch, identity=identity)
        atomic_torch_save(torch, state, latest)
        data.write_json(OUT / "train_status_public.json", dict(epoch=epoch, epochs=EPOCHS,
                          train_loss=tl, validation_loss=vl, best_epoch=best_epoch, best_loss=best_loss))
        print(f"HDoGReg CSAW train {epoch}/{EPOCHS}, loss={tl:.6f}, val_loss={vl:.6f}", flush=True)
    data.write_json(finished, dict(identity=identity, epoch=best_epoch, validation_loss=best_loss,
                                   selected_sha256=data.sha256(selected)))


def load_predictor(device_name):
    adapter, torch, device, model = runtime(device_name)
    completed = data.load_json(OUT / "train_complete_public.json")
    checkpoint = OUT / "best_csaw.pt"
    data.verify_file(checkpoint, completed["selected_sha256"])
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if saved["identity"] != completed["identity"] or saved["epoch"] != completed["epoch"]:
        raise ValueError("Selected CSAW checkpoint provenance differs")
    model.load_state_dict(saved["model"])
    model.eval().requires_grad_(False)
    source = UPSTREAM_RUN / "upstream/infer_FPN.py"
    tiling = adapter.extract(source, ["get_bounding_boxes", "predict_from_large_image"],
                             dict(torch=torch, DEVICE=str(device)))
    geometry = adapter.image_functions()

    def predict(image):
        img16 = np.rint(np.clip(image, 0, 1) * 65535).astype(np.uint16)
        gray = (img16 >> 8).astype(np.float32)
        tensor = torch.from_numpy((gray / 127.5 - 1)[None]).to(device)
        with torch.inference_mode():
            prob = tiling["predict_from_large_image"](model, tensor, kernel_size=512,
                                                      overlap=128, batch_size=1).numpy()
        if not np.isfinite(prob).all() or prob.min() < 0 or prob.max() > 1:
            raise ValueError("Invalid FPN probability")
        prob = np.floor(prob * 65535) / 65535
        normalized = img16.astype(np.float64) / 65535
        blobs = geometry["blob_detector_hdog"](normalized, min_sigma=1.18, max_sigma=3.1,
                    sigma_ratio=1.6, threshold=.006, overlap=1., hessian_thr=1.4)
        if blobs.shape == (0, 3):
            blobs = np.zeros_like(img16, dtype=bool)
        tissue = geometry["delineate_breast"](normalized)
        if prob.shape != blobs.shape or prob.shape != tissue.shape:
            raise ValueError("FPN, tissue and HDoG geometries differ")
        return prob, tissue, blobs

    def hybrid(region, tissue, blobs):
        return geometry["hybrid_approach"](region, tissue, blobs,
               hybrid_combining="overlap_based_combining", hybrid_combining_overlap=.3).astype(bool)

    return completed, predict, hybrid


def calibrate(b, rows, device):
    out = OUT / "val44_cutoff_public.json"
    done, predict, hybrid = load_predictor(device)
    if out.exists():
        if data.load_json(out)["selected_sha256"] != done["selected_sha256"]:
            raise ValueError("Cutoff belongs to a different CSAW checkpoint")
        return
    all_scores = {arm: {cut: [] for cut in THRESHOLDS} for arm in ("fpn", "hdogreg")}
    for i, row in enumerate(rows, 1):
        (image, gt, _), = data.csaw_cases([row], b.location("csaw_cache"), sample_points=False)
        if gt.any():
            prob, tissue, blobs = predict(image.astype(np.float32) / 65535)
            for cut in THRESHOLDS:
                region = prob >= cut
                all_scores["fpn"][cut].append(metrics.pixels(gt, region)["iou"])
                all_scores["hdogreg"][cut].append(metrics.pixels(gt, hybrid(region, tissue, blobs))["iou"])
        print(f"HDoGReg CSAW cutoff {i}/{len(rows)}", flush=True)
    curves = {arm: {cut: mean(scores) for cut, scores in cuts.items()} for arm, cuts in all_scores.items()}
    cuts = {arm: max(THRESHOLDS, key=lambda cut: (curve[cut], cut)) for arm, curve in curves.items()}
    data.write_json(out, dict(selected_sha256=done["selected_sha256"], positive_images=len(all_scores["fpn"][THRESHOLDS[0]]),
                              validation_images=len(rows), cutoffs=cuts, curves=curves,
                              image_preprocessing=PREPROCESSING))


def evaluate(b, device):
    completed, predict, hybrid = load_predictor(device)
    cut_file = OUT / "val44_cutoff_public.json"
    cutoff = data.load_json(cut_file)
    if cutoff["selected_sha256"] != completed["selected_sha256"]:
        raise ValueError("Validation cutoff belongs to another checkpoint")
    result_file = OUT / "inbreast293_public.json"
    census = b.location("inbreast_census")
    rows = data.inbreast_rows(census)
    if len(rows) != 293:
        raise ValueError("Unexpected INbreast cohort")
    identity = dict(checkpoint=completed["selected_sha256"], calibration=data.sha256(cut_file),
                    manifest=data.sha256(census / "INPUT_MANIFEST_PRIVATE.json"),
                    census=data.sha256(census / "PER_IMAGE_PRIVATE.json"))
    if result_file.exists():
        if data.load_json(result_file)["identity"] != identity:
            raise ValueError("Existing evaluation belongs to another checkpoint or cohort")
        return
    snapshot = b.location("inbreast_snapshot")
    root = OUT / "predictions_private"
    root.mkdir(exist_ok=True)
    index = root / "index.json"
    state = data.load_json(index) if index.exists() else dict(identity=identity, predictions={})
    if state["identity"] != identity:
        raise ValueError("Frozen predictions have different provenance")
    for i, row in enumerate(rows, 1):
        iid = row["image_id"]
        if iid in state["predictions"]:
            continue
        prob, tissue, blobs = predict(data.inbreast_image(row, snapshot))
        arms = {"fpn": prob >= cutoff["cutoffs"]["fpn"],
                "hdogreg": hybrid(prob >= cutoff["cutoffs"]["hdogreg"], tissue, blobs)}
        entry = {}
        for arm, mask in arms.items():
            path = root / f"{i:03d}_{arm}.npz"
            data.save_mask(path, mask)
            entry[arm] = dict(file=path.name, sha256=data.sha256(path))
        state["predictions"][iid] = entry
        data.write_json(index, state)
        print(f"HDoGReg CSAW-trained INbreast inference {i}/{len(rows)}", flush=True)
    records = {"fpn": [], "hdogreg": []}
    for row in rows:
        objects = data.inbreast_objects(row, snapshot)
        for arm, spec in state["predictions"][row["image_id"]].items():
            path = root / spec["file"]
            data.verify_file(path, spec["sha256"])
            records[arm].append(metrics.inbreast_scores(data.load_mask(path), objects))
    summary = {arm: metrics_report.summarize(metrics, values, True) for arm, values in records.items()}
    data.write_json(result_file, dict(model="HDoGReg (b) · CSAW-S train", identity=identity,
        image_preprocessing=PREPROCESSING, trained_epoch=completed["epoch"],
        cutoffs=cutoff["cutoffs"], metrics=summary,
        deltas=metrics_report.delta(summary["fpn"], summary["hdogreg"])))


def score_validation(b, rows, device, fold):
    output = OUT / "validation-public.json"
    completed, predict, hybrid = load_predictor(device)
    cutoff = data.load_json(OUT / "val44_cutoff_public.json")
    if cutoff["selected_sha256"] != completed["selected_sha256"]:
        raise ValueError("Validation cutoff belongs to another checkpoint")
    if output.exists():
        if data.load_json(output)["selected_sha256"] != completed["selected_sha256"]:
            raise ValueError("Validation report belongs to another checkpoint")
        return
    values = []
    for index, row in enumerate(rows, 1):
        (image, gt, _), = data.csaw_cases([row], b.location("csaw_cache"), sample_points=False)
        prob, tissue, blobs = predict(image.astype(np.float32) / 65535)
        mask = hybrid(prob >= cutoff["cutoffs"]["hdogreg"], tissue, blobs)
        values.append(metrics.pixels(gt, mask) | metrics.dense_components(gt, mask))
        print(f"HDoGReg fold {fold} validation {index}/{len(rows)}", flush=True)
    summary = metrics_report.summarize(metrics, values, external=False)
    if abs(summary["mean_iou"] - max(cutoff["curves"]["hdogreg"].values())) > 1e-10:
        raise ValueError("Validation and cutoff sweep mean IoU differ")
    data.write_json(output, {"model": "HDoGReg", "fold": fold, "seed": SEED, "preprocessing": "b",
                             "epoch": completed["epoch"], "cutoff": cutoff["cutoffs"]["hdogreg"],
                             "selected_sha256": completed["selected_sha256"], "metrics": summary,
                             "pixels": {k: sum(row[k] for row in values) for k in ("tp", "fp", "fn")}})


def main():
    global OUT
    global UPSTREAM_RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "train", "calibrate", "evaluate", "score-validation"))
    parser.add_argument("--config", type=Path, default=BENCH_DIR.parent / "pyproject.example.toml",
                        help="Path to benchmark TOML config")
    parser.add_argument("--hdogreg-upstream", type=Path, default=UPSTREAM_RUN,
                        help="Path to official HDoGReg repository / adapter directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    UPSTREAM_RUN = args.hdogreg_upstream.resolve()
    if args.fold != 1 and args.output_dir is None:
        parser.error("--output-dir is required outside fold 1")
    if args.output_dir is not None:
        OUT = args.output_dir.resolve()
        OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    b = bench.Benchmark(args.config)
    folds, _, hashes = b.splits()
    train_rows, val_rows = folds[args.fold]
    sizes = ((193, 44), (185, 52), (194, 43), (189, 48), (187, 50))
    if (len(train_rows), len(val_rows)) != sizes[args.fold - 1]:
        raise ValueError("Unexpected CSAW split sizes")
    if args.phase == "preflight":
        adapter, torch, _, model = runtime("cpu")
        model.eval()
        sample = np.zeros((PATCH, PATCH), bool)
        sample[4, 4] = True
        sample[6, 7] = True
        upstream = adapter.extract(UPSTREAM_RUN / "upstream/hdogreg/transforms.py",
            ["make_exponential_mask", "make_exponential_mask_from_binary_mask"], dict(np=np))
        expected = upstream["make_exponential_mask_from_binary_mask"](sample, 10, 1)
        np.testing.assert_allclose(proximity(sample), expected, atol=1e-7)
        data.csaw_cases([train_rows[0], val_rows[0]], b.location("csaw_cache"), sample_points=False)
        with torch.inference_mode():
            assert tuple(model(torch.zeros(1, 1, PATCH, PATCH)).shape) == (1, 1, PATCH, PATCH)
        print("HDoGReg preflight passed: split, cache, original proximity transform and fresh FPN", flush=True)
    elif args.phase == "train":
        train(b, train_rows, val_rows, hashes, args.device, args.fold)
    elif args.phase == "calibrate":
        calibrate(b, val_rows, args.device)
    elif args.phase == "score-validation":
        score_validation(b, val_rows, args.device, args.fold)
    else:
        evaluate(b, args.device)


if __name__ == "__main__":
    main()
