"""Correlate native patch descriptors with locked benchmark predictions."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata


FEATURES = {
    "dog_strength": "DoG response · max across scales",
    "dog_fine": "DoG · fine scale",
    "dog_coarse": "DoG · coarse scale",
    "contrast_cnr": "Local contrast · CNR",
    "background_texture": "Background texture",
    "background_level": "Background brightness",
    "distractor_ratio": "Nearby DoG / target DoG",
    "ridge_coherence": "Directional background",
    "area_px": "Target area",
    "aspect": "Bounding-box aspect",
    "fill": "Bounding-box fill",
    "local_tissue_fraction": "Local tissue fraction",
}
OUTCOMES = {
    "touch1": "Touch 1 px", "touch3": "Touch 3×3", "touch5": "Touch 5×5",
    "mask_within5": "Mask within 5 px", "coverage75": "Coverage ≥75%",
    "iou_all": "IoU · misses = 0", "iou_hit": "IoU · hits only",
}
TITLES = {"component": "CSAW-S components", "contour": "INbreast293 contours", "point": "INbreast293 points"}
SIGNAL_CONTROLS = {"dog_strength": ["contrast_cnr"], "dog_fine": ["contrast_cnr"], "dog_coarse": ["contrast_cnr"],
                   "contrast_cnr": ["dog_strength"], "distractor_ratio": ["dog_fine", "background_texture"]}


def prepared_outcomes(raw, who, model_count):
    if who is not None:
        raw = raw[raw.model == who]
    counts = raw.groupby("key", sort=False).size()
    assert set(counts.unique()) == ({model_count, 5*model_count} if who is None else {1, 5})
    by_target = raw.groupby("key", sort=False)[["touch1", "touch3", "touch5", "mask_within5",
                                               "coverage75", "best_component_iou"]].mean()
    by_target = by_target.rename(columns={"best_component_iou": "iou_all"})
    hit = raw[raw.best_component_iou.gt(0)]
    by_target["iou_hit"] = hit.groupby("key", sort=False).best_component_iou.mean()
    by_target["runs"] = counts
    by_target["hit_count"] = (by_target.touch1 * counts).round().astype(int)
    by_target["miss_count"] = counts - by_target.hit_count
    assert np.allclose(by_target.iou_all.fillna(0),
                       (by_target.touch1 * by_target.iou_hit).fillna(0), atol=1e-12)
    return by_target.reset_index()


def residualize(pair, controls):
    pair = pair - pair.mean(axis=0)
    if controls.size:
        controls = controls - controls.mean(axis=0)
        pair = pair - controls @ np.linalg.lstsq(controls, pair, rcond=None)[0]
    return pair


def rho_pair(pair):
    a, b = pair.T
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denominator) if denominator > 1e-10 else np.nan


def cluster_rho_ci(pair, groups, rng):
    """Resample patient groups using pooled ranks fixed at the observed sample."""
    a, b = pair.T
    sums = pd.DataFrame(dict(a=a, b=b, aa=a*a, bb=b*b, ab=a*b, n=1, group=groups)).groupby("group").sum()
    if len(sums) < 8:
        return np.nan, np.nan
    weight = rng.multinomial(len(sums), np.full(len(sums), 1/len(sums)), size=1500)
    a, b, aa, bb, ab, n = (weight @ sums.to_numpy()).T
    var = np.sqrt(np.maximum(aa - a*a/n, 0) * np.maximum(bb - b*b/n, 0))
    usable = var > 0
    if not usable.any():
        return np.nan, np.nan
    r = (ab[usable] - (a*b/n)[usable]) / var[usable]
    return tuple(np.quantile(r, [.025, .975]))


def associations(members, feature, outcome, rng, interval):
    columns = [feature, outcome, "image_group", "patient_group"]
    area_control = feature != "area_px" and members.area_px.notna().any()
    if area_control:
        columns.append("area_px")
    valid = members[columns].dropna()
    ranks = rankdata(valid[[feature, outcome]].to_numpy(), axis=0)
    pair = residualize(ranks, np.empty((len(valid), 0)))
    rho = rho_pair(pair)
    ci = cluster_rho_ci(pair, valid.patient_group.to_numpy(), rng) if interval and np.isfinite(rho) else (np.nan, np.nan)
    adjustment = rankdata(valid[["area_px"]].to_numpy(), axis=0) if area_control else np.empty((len(valid), 0))
    conditional = rho_pair(residualize(ranks, adjustment)) if area_control else np.nan
    within = pd.DataFrame(np.column_stack([ranks, adjustment]))
    within = (within - within.groupby(valid.image_group.to_numpy()).transform("mean")).to_numpy()
    within_rho = rho_pair(residualize(within[:, :2], within[:, 2:]))
    other = SIGNAL_CONTROLS.get(feature, [])
    other_signal = np.nan
    if other:
        joint = members[[feature, outcome, *other] + (["area_px"] if area_control else [])].dropna()
        ranked = rankdata(joint.to_numpy(), axis=0)
        other_signal = rho_pair(residualize(ranked[:, :2], ranked[:, 2:]))
    return dict(n_targets=len(valid), n_images=int(valid.image_group.nunique()), n_patients=int(valid.patient_group.nunique()),
                spearman=rho, cluster_ci_low=ci[0], cluster_ci_high=ci[1], partial_area=conditional,
                within_image_partial_area=within_rho, partial_other_signal_and_area=other_signal,
                other_signal_controls=" + ".join(other))


def calculate(profile, raw):
    rng = np.random.default_rng(420)
    profile = profile.copy()
    profile["patient_group"] = profile.reference_fold.astype(str) + "/" + profile.patient
    profile["image_group"] = profile.patient_group + "/" + profile.image
    summary, target_rows = [], []
    models = sorted(raw.model.unique())
    for model in [None, *models]:
        target = prepared_outcomes(raw, model, len(models))
        merged = profile.merge(target, on="key", validate="one_to_one")
        assert len(merged) == len(profile)
        if model is None:
            target_rows = merged[["key", "dataset", "kind", "runs", "hit_count", "miss_count", *OUTCOMES]]
        for kind, subset in merged.groupby("kind"):
            for feature in FEATURES:
                if subset[feature].nunique() <= 1:
                    continue
                for outcome in OUTCOMES:
                    if subset[outcome].nunique() <= 1:
                        continue
                    summary.append(dict(kind=kind, model=f"all{len(models)}" if model is None else model,
                                        descriptor=feature, outcome=outcome,
                                        **associations(subset, feature, outcome, rng, model is None)))
    return pd.DataFrame(summary), target_rows


def figure(overall, path, model_count):
    fig, axes = plt.subplots(1, 3, figsize=(15.9, 6.6), layout="constrained", sharey=True)
    for ax, kind in zip(axes, ("component", "contour", "point"), strict=True):
        values = overall[overall.kind == kind].pivot(index="descriptor", columns="outcome", values="spearman")
        outcomes = [k for k in OUTCOMES if k in values]
        values = values.reindex(index=FEATURES, columns=outcomes)
        matrix = values.to_numpy()
        art = ax.imshow(matrix, vmin=-.8, vmax=.8, cmap="RdBu", aspect="auto")
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                ax.text(col, row, f"{value:+.2f}" if np.isfinite(value) else "·", ha="center", va="center",
                        fontsize=9, color="white" if abs(value) >= .47 else "#1f2937")
        ax.set_title(TITLES[kind], fontsize=13, fontweight="bold")
        ax.set_xticks(range(len(outcomes)), [OUTCOMES[x] for x in outcomes], rotation=35, ha="right")
        ax.set_yticks(range(len(FEATURES)), list(FEATURES.values()), fontsize=9)
    fig.colorbar(art, ax=axes, shrink=.76, pad=.015, label="Spearman ρ")
    fig.suptitle(f"Patch features and performance across {model_count} locked models", fontsize=17, fontweight="bold")
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Directory containing patch-model-scores.csv.gz and patch-profiles.csv.gz")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to input_dir)")
    args = parser.parse_args()
    out_dir = (args.out_dir or args.input_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.input_dir / "patch-model-scores.csv.gz")
    profile = pd.read_csv(args.input_dir / "patch-profiles.csv.gz")
    n_models = raw.model.nunique()
    assert n_models == 14 and len(raw) == 35390 * 14 and len(profile) == 8506
    table, targets = calculate(profile, raw)
    all_models = table.model == f"all{n_models}"
    overall = table[all_models]
    for name, value in (("correlation-overall.csv", overall), ("correlation-by-model.csv", table[~all_models]),
                        ("correlation-target-outcomes.csv.gz", targets)):
        value.to_csv(out_dir / name, index=False, float_format="%.7g")
    feature_pairs = []
    for kind, group in profile.groupby("kind"):
        matrix = group[list(FEATURES)].corr(method="spearman")
        feature_pairs.append(matrix.stack().dropna().rename("spearman").rename_axis(["descriptor", "other_descriptor"])
                             .reset_index().assign(kind=kind))
    pd.concat(feature_pairs).to_csv(out_dir / "correlation-between-descriptors.csv", index=False, float_format="%.7g")
    figure(overall, out_dir / "correlation-heatmap.png", n_models)
    print(f"DONE {len(overall)} overall and {len(table)-len(overall)} model-specific estimates for {len(targets)} targets", flush=True)


if __name__ == "__main__":
    main()
