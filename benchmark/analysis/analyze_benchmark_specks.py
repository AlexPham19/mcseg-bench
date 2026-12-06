"""Measure native benchmark speck crops and locked predictions on CPU."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd


MODELS = ("unet", "dinov3_s", "dinov3_l", "dinounet_l", "medsam_b", "efficientnet_b5",
          "mammo_clip_b5", "swin_t", "deepmica", "hdogreg", "dinounet_s", "nnunet2d", "swinunet", "frunet")
EXPECTED = {("CSAW-S", "component"): 1785, ("INbreast293", "contour"): 2678, ("INbreast293", "point"): 4043}
SCORE_NAMES = ("touch1", "touch3", "touch5", "mask_within5", "nearest_mask_px", "coverage25", "coverage50",
               "coverage75", "best_component_iou", "best_component_dice", "patch_target_iou", "outer_mask_fraction")
PRIMARY = {"point": "touch1", "contour": "best_component_iou", "component": "best_component_iou"}
DISPLAY = dict(zip(MODELS, ("U-Net", "DINOv3-S", "DINOv3-L", "DINO U-Net-L", "MedSAM-B", "EfficientNet-B5",
                            "MammoCLIP-B5", "Swin-T", "DeepMiCa", "HDoGReg", "DINO U-Net-S", "nnU-Net 2D",
                            "Swin U-Net", "FR-U-Net"), strict=True))


def read_png(path):
    value = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if value is None or value.ndim != 2:
        raise ValueError(f"Invalid native crop: {path}")
    return value


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


def robust_scale(values):
    center = float(np.median(values))
    return center, max(1.4826 * float(np.median(np.abs(values - center))), 1e-4)


def features(image, target, source):
    y, x = np.nonzero(target)
    width, height = int(np.ptp(x)) + 1, int(np.ptp(y)) + 1
    nearest = cv2.distanceTransform((~target).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    signal = nearest <= np.sqrt(2) + 1e-5 if source == "point" else target
    tissue = image > .015
    ring = (nearest >= 4) & (nearest <= 14) & tissue
    if ring.sum() < 24:
        ring = (nearest >= 4) & (nearest <= 25) & tissue
    far = (nearest >= 4) & (nearest <= 16)
    result = {"patch_side": image.shape[0], "area_px": len(x) if source != "point" else None,
              "aspect": max(width, height) / min(width, height) if source != "point" else None,
              "fill": len(x) / (width * height) if source != "point" else None,
              "local_tissue_fraction": float(tissue[nearest <= 16].mean()), "background_px": int(ring.sum())}
    if ring.sum() < 24:
        return result, nearest, far
    background, variation = robust_scale(image[ring])
    g07, g14, g28 = (cv2.GaussianBlur(image, (0, 0), s) for s in (.7, 1.4, 2.8))
    fine, coarse = g07 - g14, g14 - g28
    fine_bg, fine_scale = robust_scale(fine[ring])
    coarse_bg, coarse_scale = robust_scale(coarse[ring])
    gx, gy = cv2.Sobel(g14, cv2.CV_32F, 1, 0)[ring], cv2.Sobel(g14, cv2.CV_32F, 0, 1)[ring]
    xx, yy, xy = float(np.mean(gx**2)), float(np.mean(gy**2)), float(np.mean(gx * gy))
    p_fine, p_coarse = float(fine[signal].max()) - fine_bg, float(coarse[signal].max()) - coarse_bg
    distractor = max(float(np.quantile(fine[ring], .95)) - fine_bg, 0.)
    result.update(background_level=background, background_texture=fine_scale,
                  contrast_cnr=(float(np.quantile(image[signal], .90)) - background) / variation,
                  dog_fine=p_fine / fine_scale, dog_coarse=p_coarse / coarse_scale,
                  dog_strength=max(p_fine / fine_scale, p_coarse / coarse_scale),
                  distractor_ratio=distractor / max(p_fine, 1e-4),
                  ridge_coherence=np.hypot(xx - yy, 2 * xy) / max(xx + yy, 1e-10))
    return result, nearest, far


def masks_score(pred, target, nearest, far, kind):
    area = int(target.sum())
    hits = pred & target
    n_hits = int(hits.sum())
    distance = float(nearest[pred].min()) if pred.any() else None
    outer = float(pred[far].mean()) if far.any() else None
    if kind == "point":
        y, x = np.nonzero(target)
        if area != 1:
            raise ValueError("Expected one labeled pixel for an annotated point")
        y, x = int(y[0]), int(x[0])
        touch3, touch5 = (int(pred[max(y-r, 0):y+r+1, max(x-r, 0):x+r+1].any()) for r in (1, 2))
        return (n_hits, touch3, touch5, int(distance is not None and distance <= 5), distance,
                None, None, None, None, None, None, outer)
    cover = best_iou = best_dice = 0.
    if n_hits:
        _, labels, stats, _ = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
        ids, overlap = np.unique(labels[hits], return_counts=True)
        predicted = stats[ids, cv2.CC_STAT_AREA]
        cover = float(overlap.max()) / area
        best_iou = float(np.max(overlap / (area + predicted - overlap)))
        best_dice = float(np.max(2 * overlap / (area + predicted)))
    patch_iou = n_hits / (area + int(pred.sum()) - n_hits)
    return (int(n_hits > 0), None, None, None, distance, int(cover >= .25), int(cover >= .50), int(cover >= .75),
            best_iou, best_dice, patch_iou, outer)


def prepare(root, receipts):
    groups = {}
    for dataset_dir in ("CSAW-S", "InBreast"):
        dataset = "INbreast293" if dataset_dir == "InBreast" else "CSAW-S"
        for image in sorted((root / dataset_dir).glob("fold_*/patient_*/img_*")):
            fold, patient, name = image.relative_to(root / dataset_dir).parts
            fold = int(fold.removeprefix("fold_"))
            index = (dataset, patient, name, 0 if dataset == "INbreast293" else fold)
            point_names = set()
            if dataset == "INbreast293":
                receipt = (receipts / image.relative_to(root)).with_suffix(".json")
                if receipt.is_file():
                    point_names = set(json.loads(receipt.read_text())["points"])
            groups.setdefault(index, []).append((fold, image, point_names))
    return sorted(groups.items())


def process_image(job):
    (dataset, patient, name, single_fold), images, models = job
    cv2.setNumThreads(1)
    _, first, kind_points = images[0]
    specks = sorted(p.name for p in first.glob("speck_*"))
    if len(images) != (5 if dataset == "INbreast293" else 1) or not specks:
        raise ValueError(f"Invalid crop grouping: {job[0]}")
    for _, image, point_names in images:
        if point_names != kind_points or sorted(p.name for p in image.glob("speck_*")) != specks:
            raise ValueError(f"Different reference inventory between folds for {job[0]}")

    view = name.split("_")[-1].upper()
    observations, scores = [], []
    for speck in specks:
        kind = "component" if dataset == "CSAW-S" else "point" if speck in kind_points else "contour"
        folder = first / speck
        image = read_png(folder / "Original.png")
        target = read_png(folder / "GT.png") > 0
        if image.dtype != np.uint16 or image.shape != target.shape or not target.any():
            raise ValueError(f"Bad reference geometry: {folder}")
        descriptor, nearest, far = features(image.astype(np.float32) / 65535, target, kind)
        key = f"{dataset}/{single_fold}/{patient}/{name}/{speck}"
        observations.append(dict(key=key, dataset=dataset, kind=kind, patient=patient, image=name,
                                 view=view if view in {"CC", "MLO"} else "unknown",
                                 speck=speck, reference_fold=images[0][0], **descriptor))
        expected = (digest(folder / "Original.png"), digest(folder / "GT.png")) if len(images) > 1 else None
        for fold, source, _ in images:
            path = source / speck
            if path != folder and (digest(path / "Original.png"), digest(path / "GT.png")) != expected:
                raise ValueError(f"Image or GT differs between folds: {path}")
            for model in models:
                pred = read_png(path / f"{model}.png") > 0
                if pred.shape != target.shape:
                    raise ValueError(f"Wrong prediction crop shape: {path}, {model}")
                scores.append((key, fold, model, *masks_score(pred, target, nearest, far, kind)))
    return observations, scores


def write_csv(table, path):
    table.to_csv(path, index=False, float_format="%.7g")


def tertiles(values):
    q1, q2 = values.quantile([1/3, 2/3])
    groups = pd.Series(np.select([values <= q1, values <= q2], ["low", "mid"], default="high"), index=values.index)
    return groups.where(values.notna(), "missing"), (float(q1), float(q2))


def summarize(obs, raw, output, models):
    joined = raw.merge(obs[["key", "dataset", "kind", "patient"]], on="key", validate="many_to_one")
    average = raw.groupby(["key", "model"], sort=False)[list(SCORE_NAMES)].mean().reset_index()
    summaries, profile_tables, bins = [], [], []
    features_to_bin = ["dog_strength", "dog_fine", "dog_coarse", "contrast_cnr", "background_texture",
                       "background_level", "distractor_ratio", "ridge_coherence", "aspect", "fill"]
    for (dataset, kind), members in obs.groupby(["dataset", "kind"], sort=False):
        members = members.copy()
        primary = PRIMARY[kind]
        keys = set(members.key)
        locked = joined[joined.key.isin(keys)]
        values = average[average.key.isin(keys)]
        by_fold = locked.groupby(["model", "fold"])[list(SCORE_NAMES)].mean().reset_index()
        baseline = values.groupby("model")[primary].mean().idxmax()
        groups = {"all": pd.Series("all", index=members.index), "view": members.view,
                  "local_tissue": members.local_tissue_fraction.lt(.9).map({True: "<90%", False: ">=90%"})}
        if kind != "point":
            groups["area_px"] = pd.cut(members.area_px, [0, 4, 12, 30, np.inf], labels=["1-4", "5-12", "13-30", "31+"])
        for feature in features_to_bin:
            if feature not in members or members[feature].notna().sum() == 0:
                continue
            groups[feature], (q1, q2) = tertiles(members[feature])
            bins.append(dict(dataset=dataset, kind=kind, feature=feature, low_upper=q1, mid_upper=q2))
        groups["dog_x_texture"] = groups["dog_strength"].str.cat(groups["background_texture"], sep=" / ")
        if kind != "point":
            groups["area_x_dog"] = groups["area_px"].astype(str).str.cat(groups["dog_strength"], sep=" / ")
        profile = members.assign(**{k + "_bin": v for k, v in groups.items() if k != "all"})
        profile_tables.append(profile)
        for feature, lookup in groups.items():
            for label in lookup.dropna().unique():
                subset = members.loc[lookup == label]
                key_set = set(subset.key)
                scored = values[values.key.isin(key_set)]
                means = scored.groupby("model")[list(SCORE_NAMES)].mean()
                ranking = means[primary].rank(method="min", ascending=False)
                primary_pivot = scored.pivot(index="key", columns="model", values=primary)
                same_fold = locked[locked.key.isin(key_set)].groupby(["model", "fold"])[primary].mean().unstack(0)
                for model in models:
                    result = means.loc[model].to_dict()
                    summaries.append(dict(dataset=dataset, kind=kind, feature=feature, bin=label,
                                          n_specks=len(subset), n_images=subset[["patient", "image", "reference_fold"]].drop_duplicates().shape[0],
                                          n_patient_groups=subset[["patient", "reference_fold"]].drop_duplicates().shape[0],
                                          metric=primary, model=model, model_name=DISPLAY[model], rank=int(ranking[model]),
                                          overall_best=baseline, delta_vs_overall_best=result[primary] - means.loc[baseline, primary],
                                          paired_win_share=float((primary_pivot[model] > primary_pivot[baseline] + 1e-9).mean()),
                                          folds_beating_overall_best=int((same_fold[model] > same_fold[baseline] + 1e-9).sum()),
                                          folds_represented=len(same_fold), **result))
        by_fold.insert(0, "kind", kind)
        by_fold.insert(0, "dataset", dataset)
        write_csv(by_fold, output / f"by-fold-{dataset}-{kind}.csv")
    return pd.concat(profile_tables), pd.DataFrame(summaries), pd.DataFrame(bins), average


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    profile_path = args.output / "patch-features.csv.gz"
    raw_path = args.output / "patch-model-scores.csv.gz"
    started = time.monotonic()
    models = MODELS
    expected_predictions = 35390 * len(models)
    if profile_path.is_file() and raw_path.is_file():
        obs, raw = pd.read_csv(profile_path), pd.read_csv(raw_path)
    else:
        jobs = prepare(args.root, args.root.parent / "overlay-point-iou")
        observations, score_rows = [], []
        print(f"Scoring {len(jobs)} unique positive image groups with {args.workers} CPU workers", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for i, (members, rows) in enumerate(pool.map(process_image, [(key, images, models) for key, images in jobs], chunksize=1), 1):
                observations.extend(members)
                score_rows.extend(rows)
                if i == 1 or i % 35 == 0 or i == len(jobs):
                    print(f"{i}/{len(jobs)} image groups, {len(score_rows)} model crops, {time.monotonic()-started:.0f}s", flush=True)
        obs = pd.DataFrame(observations)
        raw = pd.DataFrame(score_rows, columns=("key", "fold", "model", *SCORE_NAMES))
        assert not obs.key.duplicated().any()
        assert obs.groupby(["dataset", "kind"]).size().to_dict() == EXPECTED
        assert len(raw) == expected_predictions and not raw.duplicated(["key", "fold", "model"]).any()
        for table, path in ((obs, profile_path), (raw, raw_path)):
            pending = path.with_suffix(".part")
            with gzip.open(pending, "wt", newline="") as handle:
                write_csv(table, handle)
            pending.replace(path)
    assert len(raw) == expected_predictions and set(raw.model) == set(models)
    profile, scores, cutoffs, average = summarize(obs, raw, args.output, models)
    write_csv(profile, args.output / "patch-profiles.csv.gz")
    write_csv(scores, args.output / "performance-by-patch-type.csv")
    write_csv(cutoffs, args.output / "feature-cutoffs.csv")
    write_csv(average, args.output / "fivefold-speck-means.csv.gz")
    print(f"DONE {len(obs)} unique specks / {len(raw)} model crops in {time.monotonic()-started:.0f}s", flush=True)


if __name__ == "__main__":
    main()
