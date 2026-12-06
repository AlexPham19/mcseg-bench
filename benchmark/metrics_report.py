"""Project benchmark summaries and paired metric deltas."""

from statistics import mean


def _ratio(n, d):
    return n / d if d else None


def _f2(p, r):
    if p is None or r is None:
        return None
    return 5 * p * r / (4 * p + r) if p or r else 0.0


def summarize(scorer, rows, external):
    result = scorer.summarize(rows)
    tp, fp, fn = (sum(row[k] for row in rows) for k in ("tp", "fp", "fn"))
    p = [row["tp"] / (row["tp"] + row["fp"]) for row in rows if row["tp"] + row["fp"]]
    r = [row["tp"] / (row["tp"] + row["fn"]) for row in rows if row["tp"] + row["fn"]]
    mean_p, mean_r = mean(p) if p else None, mean(r) if r else None
    pooled_p, pooled_r = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    contours = sum(row["contours" if external else "components"] for row in rows)
    points = sum(row["points"] for row in rows) if external else 0
    return result | {
        "contour_count": contours,
        "point_count": points,
        "contour_recall_by_coverage": [_ratio(n, contours) for n in result["contour_coverage"]],
        "mean_pixel_precision": mean_p,
        "mean_pixel_recall": mean_r,
        "pooled_pixel_precision": pooled_p,
        "pooled_pixel_recall": pooled_r,
        "f2_from_mean_pr": _f2(mean_p, mean_r),
        "f2_from_pooled_pr": _f2(pooled_p, pooled_r),
        "component_fn_per_image": (result["components"] - result["matched_components"]) / len(rows),
        "pixel_fn_per_image": fn / len(rows),
        "point_exact_fn_per_image": (points - sum(row["points_exact_hits"] for row in rows)) / len(rows)
        if external
        else None,
    }


FIELDS = (
    "mean_iou",
    "mean_dice",
    "mean_pixel_precision",
    "mean_pixel_recall",
    "pooled_iou",
    "pooled_dice",
    "pooled_pixel_precision",
    "pooled_pixel_recall",
    "f2_from_mean_pr",
    "f2_from_pooled_pr",
    "point_exact_hit_rate",
    "point_recall",
    "unmatched_per_image",
    "component_fn_per_image",
    "pixel_fn_per_image",
    "point_exact_fn_per_image",
)


def delta(before, after):
    def difference(a, b):
        return b - a if a is not None and b is not None else None

    result = {k: difference(before.get(k), after.get(k)) for k in FIELDS}
    result["contour_recall_by_coverage"] = [
        difference(a, b)
        for a, b in zip(
            before["contour_recall_by_coverage"],
            after["contour_recall_by_coverage"],
            strict=True,
        )
    ]
    return result
