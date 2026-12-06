"""Immutable split metadata, remote data adapters and native-resolution tiling."""

import ast
import csv
import hashlib
import importlib.util
import json
import plistlib
import subprocess
import tempfile
from pathlib import Path


FOLD_COUNTS = ((193, 44), (185, 52), (194, 43), (189, 48), (187, 50))
EXPERT_DECODER_SHA = "3c8cc775d8034d2ce78c67b60524c7c9de3e08c4237e68e60f34edec8012f6b3"

PINNED_CSAW_SPLIT_SHA256 = {
    "splits/csaw_s/development.csv": "23d1ea2840c799ec060e9b09b3abd20b450bfbec227b2fd201280dc41bbcb93c",
    "splits/csaw_s/excluded_expert_linked.csv": "8b1cc5f02ba2c43254cac75b9d69f9a1b8e713c30931d838e5fdac3ecc2bb0aa",
    "splits/csaw_s/expert_evaluation.csv": "5a20a983d961b9e7f37c827fc6525f2b977614adca17a5db21ab59be1833b0fb",
    "splits/csaw_s/fold_1/train.csv": "7b4a17226c1288dad72d9026dbe5d4b86c4a3e246732b6fa59a35cb8a9687ddf",
    "splits/csaw_s/fold_1/validation.csv": "0c239125c28610e79dad64d79084b6b39c67bc224045aa90f6b667431ad803de",
    "splits/csaw_s/fold_2/train.csv": "eecfb586d4649700c7fee757b5d481c0a7649308a2ace340213438abbcae3a85",
    "splits/csaw_s/fold_2/validation.csv": "4b108f53522075b82a04e09e113fc419dbfb11141f325259f5a5f9d9f0c1f599",
    "splits/csaw_s/fold_3/train.csv": "1296f9e6f43ec287d2faf810dbc67ee4179f36a2b3cfc4e19ef124c1d56c0626",
    "splits/csaw_s/fold_3/validation.csv": "91dd01708f7e11c9ead7bb35685227c26c8af553368f7ba0bf46fd1961877cd8",
    "splits/csaw_s/fold_4/train.csv": "fc74be308767caf73a7899375a62f5115057fe1a31d1ba421deef3d932459b76",
    "splits/csaw_s/fold_4/validation.csv": "fdbe4cb6a6f578a85dd0e691d381f7422126fafee455449125155ce1f9830d62",
    "splits/csaw_s/fold_5/train.csv": "b017e3db7d4ace794f4e82e2973ca2e0d6d9769107d69944533a3c5f9abfa458",
    "splits/csaw_s/fold_5/validation.csv": "aaa6f6c615ffb647d44dd2d002917ee11e83d1d283cacd9dca8b5c15b6d67dbf",
}


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify_file(path, expected):
    if not expected or sha256(path) != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}")


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        writer(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, payload):
    atomic_write(path, lambda out: out.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def split_roles(checkout, commit):
    """Compare each used CSV with the pinned Git blob, preserving string IDs."""
    checkout = Path(checkout)
    hashes = {}

    def table(name):
        relative = f"splits/csaw_s/{name}.csv"
        raw = (checkout / relative).read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(raw).hexdigest()
        try:
            pinned = subprocess.check_output(
                ["git", "-C", str(checkout), "show", f"{commit}:{relative}"], stderr=subprocess.PIPE
            )
            if raw != pinned.replace(b"\r\n", b"\n"):
                raise ValueError(f"Working copy differs from the pinned split: {relative}")
        except (subprocess.CalledProcessError, FileNotFoundError):
            expected = PINNED_CSAW_SPLIT_SHA256.get(relative)
            if not expected or digest != expected:
                raise ValueError(f"Split file SHA-256 mismatch (expected pinned {commit}): {relative}")
        hashes[relative] = digest
        rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
        for row in rows:
            iid = row["image_id"]
            if not iid or Path(iid).name != iid or not row["group_id"]:
                raise ValueError(f"Invalid split row in {relative}")
        index = {row["image_id"]: row for row in rows}
        if len(index) != len(rows):
            raise ValueError(f"Duplicate image in {relative}")
        return index

    development = table("development")
    expert = table("expert_evaluation")
    excluded = table("excluded_expert_linked")
    groups = lambda rows: {row["group_id"] for row in rows.values()}
    if (len(development), len(groups(development)), len(expert), len(groups(expert))) != (237, 115, 26, 23):
        raise ValueError("Unexpected development or Expert26 cohort size")
    if set(excluded) & set(development) or groups(excluded) & groups(development):
        raise ValueError("An excluded expert-linked development group entered the five folds")
    folds = {}
    seen_images, seen_groups = set(), set()
    for fold, counts in enumerate(FOLD_COUNTS, 1):
        train = table(f"fold_{fold}/train")
        dev = table(f"fold_{fold}/validation")
        tg, vg = groups(train), groups(dev)
        if (len(train), len(dev), len(tg), len(vg)) != (*counts, 92, 23):
            raise ValueError(f"Unexpected sizes in fold {fold}")
        if set(train) & set(dev) or tg & vg or (train | dev) != development:
            raise ValueError(f"Invalid development partition in fold {fold}")
        if seen_images & set(dev) or seen_groups & vg:
            raise ValueError(f"Duplicate validation image or group in fold {fold}")
        seen_images.update(dev)
        seen_groups.update(vg)
        folds[fold] = (list(train.values()), list(dev.values()))
    if seen_images != set(development) or seen_groups != groups(development):
        raise ValueError("Validation folds do not exhaust the development cohort")
    return folds, expert, hashes


def normalize(image):
    """Match the historical nonminimum-supported percentile scaling."""
    import numpy as np

    image = np.asarray(image, dtype=np.float32)
    active = image[image > image.min()]
    if not active.size:
        return np.zeros_like(image)
    low, high = np.percentile(active, (0.1, 99.99))
    if high <= low:
        raise ValueError("Invalid E220 intensity normalization")
    return np.clip((image - low) / (high - low), 0, 1)


def quantize(image):
    import numpy as np

    return np.rint(normalize(image) * 65535).astype(np.uint16)


def csaw_cases(rows, cache, *, sample_points):
    import numpy as np

    cases = []
    for row in rows:
        key = row["image_id"]
        image = np.load(cache / f"{key}_image.npy", mmap_mode="r")
        mask = np.load(cache / f"{key}_mask.npy", mmap_mode="r")
        if image.dtype != np.uint16 or mask.dtype != np.uint8 or image.shape != mask.shape or image.ndim != 2:
            raise ValueError("Invalid E220 CSAW cache geometry")
        points = np.load(cache / f"{key}_coords.npy", mmap_mode="r") if sample_points else None
        cases.append((image, mask if sample_points else mask.astype(bool), points))
    return cases


class PatchDataset:
    """Historical E220 sampling and augmentation with the pinned benchmark groups."""

    def __init__(self, rows, cases, recipe, seed, epoch):
        from collections import defaultdict

        self.cases = cases
        self.recipe = recipe
        self.seed = seed
        self.epoch = epoch
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[row["group_id"]].append(i)
        self.groups = [groups[key] for key in sorted(groups)]
        self.positive_groups = [[i for i in group if len(cases[i][2])] for group in self.groups]
        self.positive_groups = [group for group in self.positive_groups if group]
        if not self.positive_groups:
            raise ValueError("No positive examples for the E220 sampler")

    def __len__(self):
        return self.recipe["steps_per_epoch"] * self.recipe["batch"]

    def __getitem__(self, index):
        import numpy as np
        import torch

        rng = np.random.default_rng(self.seed + self.epoch * 1000000 + index)
        arm = rng.random()
        groups = self.positive_groups if arm < .65 else self.groups
        choices = groups[int(rng.integers(len(groups)))]
        image, mask, coordinates = self.cases[choices[int(rng.integers(len(choices)))]]
        height, width = image.shape
        patch = self.recipe["patch"]
        if arm < .65:
            cy, cx = coordinates[int(rng.integers(len(coordinates)))]
            cy += rng.integers(-patch // 4, patch // 4 + 1)
            cx += rng.integers(-patch // 4, patch // 4 + 1)
        else:
            for _ in range(80):
                cy, cx = int(rng.integers(height)), int(rng.integers(width))
                if image[cy, cx] / 65535 > (.20 if arm < .85 else .015):
                    break
        y = int(np.clip(cy - patch // 2, 0, max(0, height - patch)))
        x = int(np.clip(cx - patch // 2, 0, max(0, width - patch)))
        a = image[y:y + patch, x:x + patch].astype(np.float32) / 65535
        g = mask[y:y + patch, x:x + patch].astype(np.float32)
        if a.shape != (patch, patch) or g.shape != a.shape:
            raise ValueError("E220 requires a full native crop")
        turns = int(rng.integers(4))
        a, g = np.rot90(a, turns), np.rot90(g, turns)
        if rng.random() < .5:
            a, g = np.fliplr(a), np.fliplr(g)
        a = np.clip(a ** rng.uniform(.9, 1.1) * rng.uniform(.9, 1.1)
                    + rng.normal(0, rng.uniform(0, .003), a.shape), 0, 1).astype(np.float32)
        return torch.from_numpy(a.copy()[None]), torch.from_numpy(g.copy()[None])


def tissue_mask(image):
    import numpy as np
    from scipy import ndimage

    labels, count = ndimage.label(image > .015)
    if not count:
        return np.zeros(image.shape, dtype=bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(labels == int(sizes.argmax()))


def tile_starts(length, patch, stride):
    end = max(0, length - patch)
    return sorted({*range(0, end + 1, stride), end})


def tiled_probabilities(image, predict, *, patch, stride, batch):
    """The callback takes a batch of native grayscale tiles and returns probabilities."""
    import numpy as np

    height, width = image.shape
    if not height or not width or not 0 < stride <= patch or batch < 1:
        raise ValueError("Invalid image or tiling parameters")
    image = np.pad(image, ((0, max(0, patch - height)), (0, max(0, patch - width))), mode="edge")
    starts = [(y, x) for y in tile_starts(image.shape[0], patch, stride)
              for x in tile_starts(image.shape[1], patch, stride)]
    axis = np.maximum(np.hanning(patch), .05)
    hann = axis[:, None] * axis[None, :]
    weighted = np.zeros(image.shape, dtype=np.float64)
    weights = np.zeros_like(weighted)
    for start in range(0, len(starts), batch):
        positions = starts[start:start + batch]
        tiles = np.stack([image[y:y + patch, x:x + patch] for y, x in positions])
        prediction = predict(tiles)
        if prediction.shape != tiles.shape or not np.isfinite(prediction).all():
            raise ValueError("Model returned invalid tile probabilities")
        for (y, x), probability in zip(positions, prediction, strict=True):
            area = np.s_[y:y + patch, x:x + patch]
            weighted[area] += probability * hann
            weights[area] += hann
    return (weighted / weights)[:height, :width]


def expert_rows(manifest, expert, expert_a_root=None):
    records = load_json(manifest)["cohort"]
    by_id = {row["image_id"]: row for row in records}
    if len(records) != 26 or set(by_id) != set(expert):
        raise ValueError("Expert manifest membership differs from the pinned split")
    result = []
    for iid, split in expert.items():
        row = by_id[iid]
        source_group = str(row["patient_id"])
        if source_group.split("/")[-1] != split["group_id"].split("/")[-1]:
            raise ValueError("Expert reference grouping differs from the pinned split")
        row["group_id"] = split["group_id"]
        original_a = Path(row["mask_paths"].get("annotator_1", ""))
        if not original_a.is_file() and expert_a_root:
            digest = row["mask_sha256s"]["annotator_1"]
            candidates = (expert_a_root / f"{digest}.png", expert_a_root / original_a.name,
                          expert_a_root / f"{iid}.png")
            original_a = next((path for path in candidates if path.is_file()), candidates[0])
        row["mask_paths"]["annotator_1"] = str(original_a)
        result.append(row)
    return result


def expert_image(row):
    import numpy as np
    from PIL import Image

    path = Path(row["image_path"])
    verify_file(path, row["image_sha256"])
    with Image.open(path) as image:
        raw = np.asarray(image).copy()
    if raw.shape != tuple(row["shape"]) or raw.ndim != 2:
        raise ValueError("Expert image does not match the registered native geometry")
    return quantize(raw).astype(np.float32) / 65535


def expert_mask(row, annotator, decoder):
    import numpy as np
    from PIL import Image

    path = Path(row["mask_paths"][annotator])
    digest = row["mask_sha256s"][annotator]
    verify_file(path, digest)
    with Image.open(path) as image:
        raw = np.asarray(image).copy()
    mask = decoder.decode_native_mask(raw, row["shape"], role="expert", source_sha256=digest)
    if mask.shape != tuple(row["shape"]):
        raise ValueError("Expert mask does not match the registered native geometry")
    return mask.astype(bool)


def inbreast_rows(census):
    rows = load_json(census / "INPUT_MANIFEST_PRIVATE.json")
    audit = load_json(census / "PER_IMAGE_PRIVATE.json")
    if len(rows) != 410 or len(audit) != 410 or len({row["image_id"] for row in rows}) != 410:
        raise ValueError("Unexpected INbreast census membership")
    selected = []
    points, contours = 0, 0
    for index, (row, entry) in enumerate(zip(rows, audit, strict=True), 1):
        if entry["alias"] != f"IN-{index:03d}" or entry.get("image_id", row["image_id"]) != row["image_id"]:
            raise ValueError("INbreast census order differs from the historical snapshot")
        if not entry["has_cluster"] and not entry["ambiguous"] and entry["point_gt"] + entry["contour_gt"]:
            selected.append({**row, "group_id": str(row["patient_id"]),
                             "point_gt": entry["point_gt"], "contour_gt": entry["contour_gt"]})
            points += entry["point_gt"]
            contours += entry["contour_gt"]
    if (len(selected), points, contours) != (293, 4043, 2678):
        raise ValueError("INbreast293 filter does not reproduce the registered cohort")
    return selected


def inbreast_image(row, snapshot):
    import numpy as np

    cache = snapshot / "derived" / "inbreast" / Path(row["patch_store"]).name
    with np.load(cache, allow_pickle=False) as payload:
        tiles = payload["image"]
    transform = row["transform"]
    height, width = transform["padded_shape"]
    crop = tiles.reshape(height // 256, width // 256, 256, 256).transpose(0, 2, 1, 3).reshape(height, width)
    image = np.full(transform["native_shape"], transform["black_stored_value"], dtype=row["dtype"])
    x0, y0, x1, y1 = transform["crop_xyxy"]
    image[y0:y1, x0:x1] = crop[:y1 - y0, :x1 - x0]
    if hashlib.sha256(image.tobytes()).hexdigest() != row["pixels_sha256"]:
        raise ValueError("INbreast reconstruction failed the native pixel checksum")
    if transform["photometric"] == "MONOCHROME1":
        image = float(image.max()) + float(image.min()) - image.astype(np.float32)
    return quantize(image).astype(np.float32) / 65535


def inbreast_objects(row, snapshot):
    path = snapshot / "raw" / "INbreast" / "AllXML" / f"{row['image_id']}.xml"
    verify_file(path, row["source_xml_sha256"])
    rois = plistlib.loads(path.read_bytes())["Images"][0]["ROIs"]
    objects = []
    for roi in rois:
        name = roi.get("Name", "").strip().casefold()
        if name in {"cluster", "calcifications"}:
            raise ValueError("Excluded INbreast annotation appears in the selected cohort")
        if name == "calcification":
            points = [ast.literal_eval(point) for point in roi["Point_px"]]
            if len(points) != 1 and len(points) < 3:
                raise ValueError("Invalid individual INbreast ROI")
            objects.append(points)
    point_count = sum(len(points) == 1 for points in objects)
    if (point_count, len(objects) - point_count) != (row["point_gt"], row["contour_gt"]):
        raise ValueError("INbreast XML does not match registered counts")
    return objects


def save_mask(path, mask):
    import numpy as np

    def write(out):
        with out.open("wb") as handle:
            np.savez_compressed(handle, shape=mask.shape, mask=np.packbits(mask.reshape(-1)))

    atomic_write(path, write)


def load_mask(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as payload:
        shape = tuple(payload["shape"])
        return np.unpackbits(payload["mask"], count=int(np.prod(shape))).reshape(shape).astype(bool)
