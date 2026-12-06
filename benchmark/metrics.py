"""Validation-only model selection and annotation-relative segmentation metrics."""

from collections import defaultdict
from statistics import mean, stdev

import numpy as np


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def pixels(gt, pred):
    if gt.shape != pred.shape:
        raise ValueError("Prediction and reference have different native shapes")
    tp = int(np.count_nonzero(gt & pred))
    positive = int(np.count_nonzero(gt))
    predicted = int(np.count_nonzero(pred))
    return {"tp": tp, "fp": predicted - tp, "fn": positive - tp,
            "iou": ratio(tp, positive + predicted - tp), "dice": ratio(2 * tp, positive + predicted),
            "positive": positive > 0}


def validation_iou(cases, infer, cutoffs):
    """Macro IoU per cutoff, using native probability maps and only positive validation images."""
    scores = np.zeros(len(cutoffs), dtype=np.float64)
    positive_images = 0
    for image, target, _ in cases:
        positive_pixels = int(target.sum())
        if not positive_pixels:
            continue
        probabilities = infer(image.astype(np.float32) / 65535)
        edges = np.asarray(cutoffs, dtype=probabilities.dtype)
        bins = np.searchsorted(edges, probabilities.reshape(-1), side="right")
        pred_counts = np.bincount(bins, minlength=len(edges) + 1)[::-1].cumsum()[::-1][1:]
        tp_counts = np.bincount(bins[target.reshape(-1)], minlength=len(edges) + 1)[::-1].cumsum()[::-1][1:]
        scores += tp_counts / (positive_pixels + pred_counts - tp_counts)
        positive_images += 1
    if not positive_images:
        raise ValueError("This validation fold has no positive images")
    return (scores / positive_images).tolist()


def select_cutoff(cutoffs, scores):
    index = max(range(len(cutoffs)), key=lambda i: (scores[i], cutoffs[i]))
    return float(cutoffs[index]), float(scores[index])


def assign(num_ref, num_pred, edges):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    if not edges:
        return np.full(num_ref, -1, dtype=int)
    rows, cols = zip(*sorted(set(edges)))
    graph = coo_matrix((np.ones(len(rows), dtype=np.uint8), (rows, cols)),
                       shape=(num_ref, num_pred)).tocsr()
    return maximum_bipartite_matching(graph, perm_type="column")


def coverage_matches(num_ref, num_pred, overlaps, areas):
    return [
        int(np.count_nonzero(assign(num_ref, num_pred, [
            (i, j) for (i, j), count in overlaps.items() if count >= fraction * areas[i]
        ]) >= 0))
        for fraction in (0, 0.25, 0.50, 0.75)
    ]


def dense_components(gt, pred):
    from scipy import ndimage

    structure = np.ones((3, 3), dtype=np.uint8)
    truth, num_ref = ndimage.label(gt, structure)
    prediction, num_pred = ndimage.label(pred, structure)
    areas = np.bincount(truth[gt], minlength=num_ref + 1)[1:]
    overlap = gt & pred
    overlaps = {}
    if overlap.any():
        pairs, counts = np.unique(np.stack((truth[overlap], prediction[overlap]), axis=1),
                                  axis=0, return_counts=True)
        overlaps = {(int(i) - 1, int(j) - 1): int(n) for (i, j), n in zip(pairs, counts)}
    coverage = coverage_matches(num_ref, num_pred, overlaps, areas)
    return {"components": num_ref, "matched": coverage[0], "unmatched": num_pred - coverage[0],
            "coverage": coverage}


def correct_expert_b(mask):
    from scipy import ndimage

    labels, count = ndimage.label(mask, np.ones((3, 3), dtype=np.uint8))
    sizes = np.bincount(labels[mask], minlength=count + 1)
    matches = np.flatnonzero(sizes[1:] == 95925) + 1
    if len(matches) > 1:
        raise ValueError("More than one 95,925-pixel Expert B candidate in an image")
    return (mask & (labels != matches[0]), 1) if len(matches) else (mask, 0)


def polygon_pixels(shape, points):
    from skimage.draw import polygon

    x, y = np.asarray(points, dtype=np.float64).T
    x0, y0 = max(0, int(np.floor(x.min()))), max(0, int(np.floor(y.min())))
    x1 = min(shape[1], int(np.ceil(x.max())) + 1)
    y1 = min(shape[0], int(np.ceil(y.max())) + 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("INbreast contour is outside the native grid")
    rows, cols = polygon(y - y0, x - x0, shape=(y1 - y0, x1 - x0))
    if not len(rows):
        raise ValueError("INbreast contour did not rasterize to a native pixel")
    return rows + y0, cols + x0


def inbreast_scores(pred, objects):
    """Historical one-to-one distance/IoU matching and point raster variants."""
    from scipy import ndimage
    from scipy.spatial import cKDTree

    height, width = pred.shape
    labels, num_pred = ndimage.label(pred, np.ones((3, 3), dtype=np.uint8))
    pred_sizes = np.bincount(labels[pred], minlength=num_pred + 1)
    centers = []
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        y, x = np.nonzero(labels[box] == index)
        centers.append((x.mean() + box[1].start, y.mean() + box[0].start))
    tree = cKDTree(centers) if centers else None
    contour = np.zeros_like(pred)
    point_pixels, point_ids, contour_ids, contour_areas = [], [], [], []
    overlap, detection = {}, []
    for index, points in enumerate(objects):
        if len(points) == 1:
            center = points[0]
            x, y = np.floor(np.asarray(center) + 0.5).astype(int)
            point_pixels.append((x, y))
            point_ids.append(index)
        else:
            rows, cols = polygon_pixels(pred.shape, points)
            contour[rows, cols] = True
            area = len(rows)
            center = (cols.mean(), rows.mean())
            ids, counts = np.unique(labels[rows, cols], return_counts=True)
            for pred_id, count in zip(ids, counts):
                if pred_id:
                    overlap[len(contour_ids), int(pred_id) - 1] = int(count)
                    if count / (area + pred_sizes[pred_id] - count) >= 0.30:
                        detection.append((index, int(pred_id) - 1))
            contour_ids.append(index)
            contour_areas.append(area)
        if tree is not None:
            detection.extend((index, int(i)) for i in tree.query_ball_point(center, 5.0))
    matched = assign(len(objects), num_pred, detection) >= 0
    scores = {}
    for side in (1, 2, 3):
        truth = contour.copy()
        for x, y in point_pixels:
            start = int(side == 3)
            end = 1 if side == 1 else 2
            y0, y1 = max(0, y - start), min(height, y + end)
            x0, x1 = max(0, x - start), min(width, x + end)
            if y0 < y1 and x0 < x1:
                truth[y0:y1, x0:x1] = True
        scores[f"{side}x{side}"] = pixels(truth, pred)
    return {
        **scores["1x1"], "pixel_variants": scores, "components": len(objects),
        "matched": int(matched.sum()), "unmatched": num_pred - int(matched.sum()),
        "points": len(point_ids), "contours": len(contour_ids),
        "points_matched": int(matched[point_ids].sum()), "contours_matched": int(matched[contour_ids].sum()),
        "points_exact_hits": sum(bool(pred[y, x]) for x, y in point_pixels if 0 <= x < width and 0 <= y < height),
        "coverage": coverage_matches(len(contour_ids), num_pred, overlap, contour_areas),
    }


def pixel_summary(rows):
    tp, fp, fn = (sum(row[key] for row in rows) for key in ("tp", "fp", "fn"))
    positives = [row for row in rows if row["positive"]]
    return {"images": len(rows), "positive_images": len(positives),
            "mean_iou": mean(row["iou"] for row in positives) if positives else None,
            "mean_dice": mean(row["dice"] for row in positives) if positives else None,
            "pooled_iou": ratio(tp, tp + fp + fn), "pooled_dice": ratio(2 * tp, 2 * tp + fp + fn)}


def summarize(rows):
    total = lambda key: sum(row[key] for row in rows)
    result = pixel_summary(rows)
    result.update(component_recall=ratio(total("matched"), total("components")),
                  components=total("components"), matched_components=total("matched"),
                  unmatched_components=total("unmatched"), unmatched_per_image=ratio(total("unmatched"), len(rows)),
                  contour_coverage=[sum(row["coverage"][i] for row in rows) for i in range(4)])
    if rows and "pixel_variants" in rows[0]:
        result["pixel_variants"] = {
            mode: pixel_summary([row["pixel_variants"][mode] for row in rows])
            for mode in ("1x1", "2x2", "3x3")
        }
        result.update(point_recall=ratio(total("points_matched"), total("points")),
                      contour_recall=ratio(total("contours_matched"), total("contours")),
                      point_exact_hit_rate=ratio(total("points_exact_hits"), total("points")))
    return result


def mean_sd(values):
    values = [value for value in values if value is not None]
    return {"mean": mean(values) if values else None, "sd": stdev(values) if len(values) > 1 else None}


def paired_iou(model_runs, baseline_runs, draws, seed):
    """Average paired run differences by image, then resample whole groups."""
    if not model_runs or model_runs.keys() != baseline_runs.keys():
        raise ValueError("Paired comparison requires the same run keys")
    image_deltas = defaultdict(list)
    reference = None
    for key in model_runs:
        def index(rows):
            indexed = {row["image_id"]: (row["group_id"], row["iou"])
                       for row in rows if row["positive"]}
            if len(indexed) != sum(row["positive"] for row in rows):
                raise ValueError("Duplicate positive image in paired comparison")
            return indexed

        new, baseline = index(model_runs[key]), index(baseline_runs[key])
        groups = {iid: group for iid, (group, _) in new.items()}
        if groups != {iid: group for iid, (group, _) in baseline.items()} or (reference is not None and groups != reference):
            raise ValueError("Paired comparison requires identical references and image groups")
        reference = groups
        for iid, (_, new_iou) in new.items():
            image_deltas[iid].append(new_iou - baseline[iid][1])
    if not image_deltas:
        return None
    grouped = defaultdict(list)
    for iid, values in image_deltas.items():
        grouped[reference[iid]].append(mean(values))
    sums = np.array([sum(grouped[key]) for key in sorted(grouped)])
    counts = np.array([len(grouped[key]) for key in sorted(grouped)])
    selection = np.random.default_rng(seed).integers(0, len(sums), size=(draws, len(sums)))
    samples = sums[selection].sum(axis=1) / counts[selection].sum(axis=1)
    return {"delta": float(sums.sum() / counts.sum()), "ci95": np.quantile(samples, (0.025, 0.975)).tolist(),
            "groups": len(sums), "images": int(counts.sum()), "paired_runs": len(model_runs)}
