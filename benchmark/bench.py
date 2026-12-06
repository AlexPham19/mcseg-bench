"""Single entry point for the local configuration and future remote jobs."""

import argparse
import csv
import itertools
import json
import math
import os
import random
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data


ROOT = Path(__file__).resolve().parent
COHORTS = ("Expert A", "Expert B", "INbreast293")
MODEL_NAMES = (
    "unet", "nnunet2d", "frunet", "efficientnet_b5", "mammo_clip_b5",
    "swin_t", "swinunet", "medsam_b", "dinov3_s", "dinov3_l", "dinounet_s", "dinounet_l",
)
SOURCE_FILES = ("bench.py", "models.py", "official_adapters.py", "data.py", "metrics.py")


class Benchmark:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.config = tomllib.loads(self.path.read_text(encoding="utf-8"))["tool"]["mcseg"]
        self.recipe = self.config["recipe"]
        self.paths = self.config["paths"]
        self.models = self.config["models"]
        self.outputs = self.resolve(self.paths["outputs"])
        if tuple(self.models) != MODEL_NAMES or self.config["folds"] != [1, 2, 3, 4, 5]:
            raise ValueError("Unexpected benchmark model or fold registry")
        if self.config["seeds"] != [420, 67, 69]:
            raise ValueError("Unexpected benchmark seeds")
        cuts = self.recipe["cutoffs"]
        if any(not 0 < cut < 1 for cut in cuts) or sorted(set(cuts)) != cuts:
            raise ValueError("Cutoffs must be unique, increasing and inside (0, 1)")
        if self.recipe["microbatches"] != [16, 8, 4, 2, 1] or self.recipe["batch"] != 16:
            raise ValueError("The E220 recipe uses an effective batch of 16")

    def resolve(self, value):
        if not value:
            return None
        return (self.path.parent / Path(value)).resolve()

    def location(self, key):
        return self.resolve(self.paths[key])

    def splits(self, checkout=None):
        return data.split_roles(checkout or self.location("splits"), self.config["split_commit"])

    def model_recipe(self, model_name):
        spec = self.models[model_name]
        if "patch" in spec or "stride" in spec:
            return {**self.recipe, "patch": spec.get("patch", self.recipe["patch"]), "stride": spec.get("stride", self.recipe["stride"])}
        return self.recipe

    def matrix(self):
        return list(itertools.product(self.models, self.config["folds"], self.config["seeds"]))

    def run_folder(self, model, fold, seed):
        return self.outputs / model / f"fold_{fold}" / f"seed_{seed}"

    def identity(self, args, split_hashes, model_info):
        return {
            "model": args.model, "fold": args.fold, "seed": args.seed,
            "recipe": self.recipe, "split_commit": self.config["split_commit"], "split_hashes": split_hashes,
            "model_provenance": model_info,
            "source_hashes": {name: data.sha256(ROOT / name) for name in SOURCE_FILES},
        }


def validate(bench, args):
    """Check configuration, pinned CSVs and file existence only."""
    checkout = Path(args.splits).resolve() if args.splits else bench.location("splits")
    result = {"matrix_runs": len(bench.matrix()), "models": list(bench.models),
              "seeds": bench.config["seeds"], "split_commit": bench.config["split_commit"]}
    missing = []
    folds, expert = None, None
    if checkout.is_dir():
        folds, expert, hashes = bench.splits(checkout)
        result["fold_counts"] = {fold: [len(train), len(dev)] for fold, (train, dev) in folds.items()}
        result["split_files_verified"] = len(hashes)
        result["expert_images"] = len(expert)
    else:
        missing.append("MCSEG-Bench split checkout")

    paths = {
        "CSAW cache": bench.location("csaw_cache"),
        "Expert manifest": bench.location("expert_manifest"),
        "Expert mask decoder": bench.location("expert_decoder"),
        "INbreast census membership": bench.location("inbreast_census") / "INPUT_MANIFEST_PRIVATE.json",
        "INbreast annotation census": bench.location("inbreast_census") / "PER_IMAGE_PRIVATE.json",
        "INbreast native cache": bench.location("inbreast_snapshot") / "derived/inbreast",
        "INbreast XML directory": bench.location("inbreast_snapshot") / "raw/INbreast/AllXML",
        "DINOv3 source": bench.location("dinov3_repo") / "hubconf.py",
        "Dino U-Net source": bench.location("dinounet_repo") / "dinounet_training.py",
        "MedSAM source": bench.location("medsam_repo") / "segment_anything/__init__.py",
        "Mammo-CLIP B5 source": bench.location("mammo_repo") / "src/codebase/breastclip/model/modules/efficientnet_custom.py",
    }
    if bench.location("dinounet_compatibility"):
        paths["Dino U-Net compatibility helper"] = bench.location("dinounet_compatibility")
    for model, spec in bench.models.items():
        if "weights" in spec:
            paths[f"{model} weights"] = bench.resolve(spec["weights"])
    missing.extend(key for key, path in paths.items() if not path.exists())
    if folds and paths["CSAW cache"].is_dir():
        ids = {row["image_id"] for roles in folds.values() for rows in roles for row in rows}
        count = sum(not (paths["CSAW cache"] / f"{iid}_{kind}.npy").is_file()
                    for iid in ids for kind in ("image", "mask", "coords"))
        if count:
            missing.append(f"{count} registered CSAW cache files")

    unverified = []
    if expert is not None and paths["Expert manifest"].is_file():
        rows = data.expert_rows(paths["Expert manifest"], expert, bench.location("expert_a_root"))
        requirements = {
            "Expert images": [Path(row["image_path"]) for row in rows],
            "Expert A masks": [Path(row["mask_paths"]["annotator_1"]) for row in rows],
            "Expert B masks": [Path(row["mask_paths"]["annotator_2"]) for row in rows],
        }
        for key, files in requirements.items():
            count = sum(not path.is_file() for path in files)
            if count:
                missing.append(f"{count} {key}")
    else:
        unverified.append("Expert26 image and A/B mask paths. Set expert_a_root if A paths need remapping.")
    if all(paths[name].is_file() for name in ("INbreast census membership", "INbreast annotation census")):
        result["inbreast_images"] = len(data.inbreast_rows(bench.location("inbreast_census")))
    result.update(missing_inputs=missing, unverified_inputs=unverified)
    print(json.dumps(result, indent=2))
    return int(bool(missing or unverified) and args.require_remote)


def runtime(device_name, seed):
    import numpy as np
    import torch

    device = torch.device(device_name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but unavailable")
        torch.cuda.set_device(device)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    bf16 = False  # Historical training uses AMP FP16. Validation and inference are FP32.
    if device.type == "cuda" and "--model" in sys.argv and sys.argv[sys.argv.index("--model") + 1] in {"dinounet_l", "dinov3_7b", "dinounet_s"}:
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This model requires BF16 support")
        bf16 = True
    return torch, device, bf16


def batch_loss(torch, model, image, target, device, bf16):
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16 if bf16 else torch.float16, enabled=device.type == "cuda"):
        logits = model(image)
    if not isinstance(logits, torch.Tensor) or logits.shape != target.shape:
        raise ValueError("Model must return one full-resolution logit plane per tile")
    logits = logits.float()
    probability = logits.sigmoid()
    dimensions = (1, 2, 3)
    dice = (2 * (probability * target).sum(dimensions) + 1) / (
        probability.sum(dimensions) + target.sum(dimensions) + 1
    )
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
    return bce + (1 - dice).mean()


def inference(torch, model, device, bf16, recipe, batch):
    @torch.inference_mode()
    def predict_tiles(tiles):
        inputs = torch.from_numpy(tiles[:, None]).to(device)
        logits = model(inputs)
        if not isinstance(logits, torch.Tensor) or logits.shape != inputs.shape:
            raise ValueError("Model returned the wrong inference tile shape")
        return logits.double().sigmoid()[:, 0].cpu().numpy()

    def predict_image(image):
        model.eval()
        probability = data.tiled_probabilities(image, predict_tiles, patch=recipe["patch"],
                                               stride=recipe["stride"], batch=batch)
        probability *= data.tissue_mask(image)
        return probability

    return predict_image


def schedule(recipe, step):
    """Historical three-epoch warmup and epoch-based cosine."""
    epoch = step // recipe["steps_per_epoch"]
    fraction = epoch / max(1, recipe["epochs"] - 1)
    cosine = .1 + .9 * (1 + math.cos(math.pi * fraction)) / 2
    return recipe["lr"] * cosine * min(1, (epoch + 1) / recipe["warmup_epochs"])


def rng_state(torch, device, sampler):
    import numpy as np

    name, keys, position, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (name, keys.tolist(), position, gaussian, cached),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "sampler": sampler.bit_generator.state,
    }


def restore_rng(torch, device, sampler, state):
    import numpy as np

    random.setstate(state["python"])
    name, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    sampler.bit_generator.state = state["sampler"]


def checkpoint(torch, path, payload):
    data.atomic_write(path, lambda temporary: torch.save(payload, temporary))


def device_summary(torch, device, bf16):
    return {
        "type": device.type, "name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "bf16": bf16, "pytorch": str(torch.__version__), "cuda": torch.version.cuda,
    }


def peak_bytes(torch, device):
    return torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None


def smoke(bench, args):
    """Train one synthetic effective batch, then check native tiling without private inputs."""
    from models import build_model
    import numpy as np

    torch, device, bf16 = runtime(args.device, args.seed)
    model, provenance = build_model(bench.config, args.model, bench.resolve, args.seed, device)
    recipe = bench.model_recipe(args.model)
    microbatch = args.microbatch
    accumulation = recipe["batch"] // microbatch
    shape = (microbatch, 1, recipe["patch"], recipe["patch"])
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=recipe["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not bf16)
    start = time.perf_counter()
    model.train()
    for _ in range(accumulation):
        inputs = torch.rand(shape, device=device)
        target = torch.zeros_like(inputs)
        target[:, :, 110, 112] = 1
        loss = batch_loss(torch, model, inputs, target, device, bf16)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite synthetic loss")
        scaler.scale(loss / accumulation).backward()
    if not any(p.grad is not None for p in model.parameters() if p.requires_grad):
        raise RuntimeError("No trainable gradients")
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise RuntimeError("Frozen backbone received gradients")
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    update_seconds = time.perf_counter() - start
    predict = inference(torch, model, device, bf16, recipe, args.inference_batch)
    synthetic = np.full((769, 1025), .5, dtype=np.float32)
    if predict(synthetic).shape != synthetic.shape:
        raise RuntimeError("Native tiling lost image extent")
    print(json.dumps(dict(model=args.model, microbatch=microbatch, loss=loss.item(),
                          update_seconds=update_seconds, peak_bytes=peak_bytes(torch, device),
                          device=device_summary(torch, device, bf16), provenance=provenance), indent=2))


def train(bench, args, folder):
    import numpy as np
    import metrics
    from models import build_model, model_state, restore_state

    recipe = bench.model_recipe(args.model)
    folds, _, split_hashes = bench.splits()
    fitting, validation = folds[args.fold]
    torch, device, bf16 = runtime(args.device, args.seed)
    model, provenance = build_model(bench.config, args.model, bench.resolve, args.seed, device)
    identity = bench.identity(args, split_hashes, provenance)
    environment = device_summary(torch, device, bf16)
    microbatch = args.microbatch
    accumulation = recipe["batch"] // microbatch
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=recipe["lr"], weight_decay=recipe["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not bf16)
    sampler = np.random.default_rng(np.random.SeedSequence([args.seed, args.fold]))
    latest = folder / "latest.pt"
    lock_path = folder / "selection.json"
    if bool(latest.is_file()) != args.resume:
        raise ValueError("Use --resume for an existing checkpoint, or start with a new run directory")
    first_epoch, step, best, history, elapsed, previous_peak = 1, 0, None, [], 0.0, 0
    if args.resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        if (saved["identity"] != identity or saved["environment"] != environment
                or saved["microbatch"] != microbatch or saved["inference_batch"] != args.inference_batch):
            raise ValueError("Resume requires matching sources, configuration, runtime and microbatch")
        first_epoch, step = saved["epoch"] + 1, saved["optimizer_step"]
        if step != saved["epoch"] * recipe["steps_per_epoch"]:
            raise ValueError("Checkpoint schedule state does not match its epoch")
        best, history, elapsed, previous_peak = (
            saved["best"], saved["history"], saved["seconds"], saved["peak_bytes"] or 0
        )
        if best:
            data.verify_file(folder / best["file"], best["sha256"])
        if lock_path.is_file():
            selection = data.load_json(lock_path)
            if selection["identity"] != identity or selection["selected"] != best:
                raise ValueError("Existing selection does not match the completed run")
            if not (folder / "summary_public.json").is_file():
                data.write_json(folder / "status.json", {"status": "trained", "epoch": recipe["epochs"]})
            print(f"{args.model} fold {args.fold} seed {args.seed} is already trained")
            return
        restore_state(model, saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        restore_rng(torch, device, sampler, saved["rng"])

    train_cases = data.csaw_cases(fitting, bench.location("csaw_cache"), sample_points=True)
    dev_cases = data.csaw_cases(validation, bench.location("csaw_cache"), sample_points=False)
    inference_batch = args.inference_batch
    predict = inference(torch, model, device, bf16, recipe, inference_batch)
    start = time.perf_counter()
    for epoch in range(first_epoch, recipe["epochs"] + 1):
        model.train()
        dataset = data.PatchDataset(fitting, train_cases, recipe, args.seed, epoch - 1)
        loader = torch.utils.data.DataLoader(dataset, batch_size=microbatch, shuffle=False,
                                             num_workers=recipe["loader_workers"],
                                             pin_memory=device.type == "cuda")
        batches = iter(loader)
        epoch_loss = torch.zeros((), device=device)
        skipped = 0
        lr = schedule(recipe, step)
        optimizer.param_groups[0]["lr"] = lr
        for _ in range(recipe["steps_per_epoch"]):
            optimizer.zero_grad(set_to_none=True)
            update_loss = torch.zeros((), device=device)
            for _ in range(accumulation):
                image, target = next(batches)
                image = image.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                loss = batch_loss(torch, model, image, target, device, bf16) / accumulation
                scaler.scale(loss).backward()
                update_loss += loss.detach()
            if not bool(torch.isfinite(update_loss)):
                raise RuntimeError(f"Non-finite train loss at epoch {epoch}, update {step + 1}")
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 5.)
            last_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            skipped += int(scaler.get_scale() < last_scale)
            step += 1
            epoch_loss += update_loss
        del batches
        result = {"epoch": epoch, "loss": epoch_loss.item() / recipe["steps_per_epoch"], "lr": lr,
                  "amp_skipped_updates": skipped}
        old_best = best
        if epoch % recipe["validation_interval"] == 0 or epoch == recipe["epochs"]:
            data.write_json(folder / "status.json", {"status": "validating", "epoch": epoch,
                                                             "epochs": recipe["epochs"]})
            grid = recipe["cutoffs"]
            scores = metrics.validation_iou(dev_cases, predict, grid)
            epoch_cutoff, iou = metrics.select_cutoff(grid, scores)
            result.update(dev_iou=iou, dev_cutoff=epoch_cutoff)
            if best is None or iou > best["iou"]:
                file = folder / f"best-{epoch:03d}.pt"
                checkpoint(torch, file, {"identity": identity, "epoch": epoch, "model": model_state(model)})
                best = {"epoch": epoch, "iou": iou, "cutoff": epoch_cutoff, "file": file.name,
                        "sha256": data.sha256(file)}
        history.append(result)
        seconds = elapsed + time.perf_counter() - start
        memory = max(previous_peak, peak_bytes(torch, device) or 0) if device.type == "cuda" else None
        if epoch % 5 == 0 or epoch == recipe["epochs"] or old_best != best:
            checkpoint(torch, latest, {
                "identity": identity, "environment": environment, "model": model_state(model),
                "epoch": epoch, "optimizer": optimizer.state_dict(), "optimizer_step": step,
                "best": best, "history": history, "seconds": seconds, "peak_bytes": memory,
                "microbatch": microbatch, "inference_batch": inference_batch,
                "scaler": scaler.state_dict(), "rng": rng_state(torch, device, sampler),
            })
            if old_best and old_best != best:
                (folder / old_best["file"]).unlink(missing_ok=True)
        data.write_json(folder / "status.json", {"status": "training", "epoch": epoch, "epochs": recipe["epochs"]})
        print(json.dumps(result), flush=True)

    data.verify_file(folder / best["file"], best["sha256"])
    selected = torch.load(folder / best["file"], map_location="cpu", weights_only=True)
    restore_state(model, selected["model"])
    grid = recipe["cutoffs"]
    scores = metrics.validation_iou(dev_cases, predict, grid)
    cutoff, iou = metrics.select_cutoff(grid, scores)
    seconds = elapsed + time.perf_counter() - start
    memory = max(previous_peak, peak_bytes(torch, device) or 0) if device.type == "cuda" else None
    data.write_json(lock_path, {
        "identity": identity, "selected": best, "cutoff": cutoff, "dev_iou_at_cutoff": iou,
        "threshold_scores": list(zip(grid, scores)), "environment": environment,
        "inference_batch": inference_batch, "microbatch": microbatch, "seconds": seconds,
        "peak_bytes": memory, "history": history,
    })
    data.write_json(folder / "status.json", {"status": "trained", "epoch": recipe["epochs"]})


def evaluation_inputs(bench, expert):
    paths = bench.paths
    manifest = bench.resolve(paths["expert_manifest"])
    census = bench.resolve(paths["inbreast_census"])
    decoder = bench.resolve(paths["expert_decoder"])
    data.verify_file(decoder, data.EXPERT_DECODER_SHA)
    experts = data.expert_rows(manifest, expert, bench.location("expert_a_root"))
    for annotator in ("annotator_1", "annotator_2"):
        missing = sum(not Path(row["mask_paths"][annotator]).is_file() for row in experts)
        if missing:
            raise FileNotFoundError(f"{missing} mask files unavailable for {annotator}")
    inbreast = data.inbreast_rows(census)
    fingerprints = {"expert_registry": data.sha256(manifest), "expert_decoder": data.sha256(decoder),
                    "inbreast_registry": data.sha256(census / "INPUT_MANIFEST_PRIVATE.json"),
                    "inbreast_census": data.sha256(census / "PER_IMAGE_PRIVATE.json")}
    return experts, inbreast, decoder, fingerprints


def freeze_predictions(folder, cases, predict, cutoff, identity, memory):
    root = folder / "predictions_private"
    progress = root / "index.json"
    state = data.load_json(progress) if progress.is_file() else {"identity": identity, "predictions": {}}
    if state["identity"] != identity or not state["predictions"].keys() <= cases.keys():
        raise ValueError("Saved predictions use different checkpoints or cohorts")
    rows = state["predictions"]
    for index, (key, read_image) in enumerate(cases.items(), 1):
        if key in rows:
            data.verify_file(root / rows[key]["file"], rows[key]["sha256"])
            continue
        started = time.perf_counter()
        mask = predict(read_image()) >= cutoff
        seconds = time.perf_counter() - started
        file = root / f"{index:03d}.npz"
        data.save_mask(file, mask)
        rows[key] = {"file": file.name, "sha256": data.sha256(file), "seconds": seconds,
                     "peak_bytes": memory()}
        data.write_json(progress, state)
        print(f"Inference {index}/{len(cases)}", flush=True)
    return root, rows


def evaluate(bench, args, folder):
    import metrics
    from models import build_model, restore_state

    _, expert, split_hashes = bench.splits()
    selection_file = folder / "selection.json"
    selection = data.load_json(selection_file)
    torch, device, bf16 = runtime(args.device, args.seed)
    model, provenance = build_model(bench.config, args.model, bench.resolve, args.seed, device)
    identity = bench.identity(args, split_hashes, provenance)
    if selection["identity"] != identity or selection["environment"]["bf16"] != bf16:
        raise ValueError("Evaluation requires the selected configuration and precision")
    chosen = selection["selected"]
    best = folder / chosen["file"]
    data.verify_file(best, chosen["sha256"])
    checkpoint_data = torch.load(best, map_location="cpu", weights_only=True)
    if checkpoint_data["identity"] != identity or checkpoint_data["epoch"] != chosen["epoch"]:
        raise ValueError("Selected checkpoint does not match the validation selection")
    restore_state(model, checkpoint_data["model"])
    experts, inbreast, decoder_path, fingerprints = evaluation_inputs(bench, expert)
    snapshot = bench.location("inbreast_snapshot")
    predict = inference(torch, model, device, bf16, bench.model_recipe(args.model), selection["inference_batch"])
    fingerprint = dict(selection=data.sha256(selection_file), inputs=fingerprints,
                       environment=device_summary(torch, device, bf16))
    public = folder / "summary_public.json"
    private = folder / "scores_private.json"
    if public.is_file():
        prior = data.load_json(public)
        data.verify_file(private, prior["private_scores_sha256"])
        if data.load_json(private)["identity"] != fingerprint:
            raise ValueError("Existing evaluation uses different inputs or runtime")
        data.write_json(folder / "status.json", {"status": "complete"})
        print("Evaluation already complete")
        return
    data.write_json(folder / "status.json", {"status": "evaluating"})
    cases = {f"expert:{row['image_id']}": lambda row=row: data.expert_image(row) for row in experts}
    cases.update({f"inbreast:{row['image_id']}": lambda row=row: data.inbreast_image(row, snapshot)
                  for row in inbreast})
    root, predictions = freeze_predictions(folder, cases, predict, selection["cutoff"], fingerprint,
                                           lambda: peak_bytes(torch, device))

    decoder = data.load_module("_mcseg_expert_decoder", decoder_path)
    records = {label: [] for label in COHORTS}
    removals, original_pixels, cleaned_pixels = 0, 0, 0
    for row in experts:
        key = f"expert:{row['image_id']}"
        pred = data.load_mask(root / predictions[key]["file"])
        for label, annotator in zip(COHORTS[:2], ("annotator_1", "annotator_2"), strict=True):
            gt = data.expert_mask(row, annotator, decoder)
            if annotator == "annotator_2":
                original_pixels += int(gt.sum())
                gt, removed = metrics.correct_expert_b(gt)
                removals += removed
                cleaned_pixels += int(gt.sum())
            records[label].append({**metrics.pixels(gt, pred), **metrics.dense_components(gt, pred),
                                   "image_id": row["image_id"], "group_id": row["group_id"]})
    if (removals, original_pixels, cleaned_pixels) != (1, 141537, 45612):
        raise ValueError("Expert B correction failed the historical parity check")

    for row in inbreast:
        key = f"inbreast:{row['image_id']}"
        pred = data.load_mask(root / predictions[key]["file"])
        objects = data.inbreast_objects(row, snapshot)
        records["INbreast293"].append({**metrics.inbreast_scores(pred, objects),
                                      "image_id": row["image_id"], "group_id": row["group_id"]})
    summary = {name: metrics.summarize(rows) for name, rows in records.items()}
    data.write_json(private, {"identity": fingerprint, "cohorts": records})
    data.write_json(public, {
        "run": {key: identity[key] for key in ("model", "fold", "seed")},
        "cohorts": summary, "provenance": provenance, "selection": chosen["epoch"],
        "cutoff": selection["cutoff"], "train_gpu_hours": selection["seconds"] / 3600
        if selection["environment"]["type"] == "cuda" else None,
        "train_peak_bytes": selection["peak_bytes"],
        "inference_peak_bytes": max(item["peak_bytes"] for item in predictions.values()) if device.type == "cuda" else None,
        "seconds_per_image": sum(item["seconds"] for item in predictions.values()) / len(predictions),
        "inference_batch": selection["inference_batch"], "environment": fingerprint["environment"],
        "protocol_sha256": data.sha256(bench.path), "private_scores_sha256": data.sha256(private),
    })
    data.write_json(folder / "status.json", {"status": "complete"})


def report(bench, _args):
    import metrics

    state, summaries, private = [], {}, {}
    run_keys = set(itertools.product(bench.config["folds"], bench.config["seeds"]))
    protocol_sha256 = data.sha256(bench.path)
    for model, fold, seed in bench.matrix():
        folder = bench.run_folder(model, fold, seed)
        status_path = folder / "status.json"
        status = data.load_json(status_path)["status"] if status_path.is_file() else "pending"
        state.append({"model": model, "fold": fold, "seed": seed, "status": status})
        if status != "complete":
            continue
        result = data.load_json(folder / "summary_public.json")
        if (result["protocol_sha256"] != protocol_sha256
                or result["run"] != {"model": model, "fold": fold, "seed": seed}):
            raise ValueError("Run summary uses a different benchmark configuration")
        data.verify_file(folder / "scores_private.json", result["private_scores_sha256"])
        pair = (fold, seed)
        summaries.setdefault(model, {})[pair] = result
        private.setdefault(model, {})[pair] = data.load_json(folder / "scores_private.json")["cohorts"]
    fields = ("mean_iou", "mean_dice", "pooled_iou", "pooled_dice", "component_recall", "unmatched_per_image",
              "point_recall", "contour_recall")
    results = {}
    ranking = {cohort: [] for cohort in COHORTS}
    for model, runs in summaries.items():
        model_result = {"completed_runs": len(runs), "cohorts": {}}
        for field in ("train_gpu_hours", "train_peak_bytes", "inference_peak_bytes", "seconds_per_image"):
            model_result[field] = metrics.mean_sd([item[field] for item in runs.values()])
        for cohort in COHORTS:
            stats = {field: metrics.mean_sd([row["cohorts"][cohort].get(field) for row in runs.values()])
                     for field in fields}
            stats["coverage"] = [metrics.mean_sd([item["cohorts"][cohort]["contour_coverage"][level]
                                                  for item in runs.values()]) for level in range(4)]
            if cohort == "INbreast293":
                stats["pixel_variants"] = {
                    mode: {field: metrics.mean_sd([item["cohorts"][cohort]["pixel_variants"][mode][field]
                                                 for item in runs.values()])
                           for field in fields[:4]} for mode in ("1x1", "2x2", "3x3")
                }
            exposure = sorted({row["provenance"]["exposure"][cohort] for row in runs.values()})
            stats["exposure"] = exposure
            eligible = (runs.keys() == run_keys and stats["mean_iou"]["mean"] is not None
                        and "confirmed_overlap" not in exposure)
            stats["ranking_eligible"] = eligible
            if eligible:
                ranking[cohort].append(model)
            if eligible and model != "unet" and private.get("unet", {}).keys() == run_keys:
                stats["paired_vs_unet"] = metrics.paired_iou(
                    {key: row[cohort] for key, row in private[model].items()},
                    {key: row[cohort] for key, row in private["unet"].items()},
                    bench.config["bootstrap_draws"], bench.config["bootstrap_seed"],
                )
            model_result["cohorts"][cohort] = stats
        results[model] = model_result
    for cohort, names in ranking.items():
        names.sort(key=lambda name: (-results[name]["cohorts"][cohort]["mean_iou"]["mean"], name))
    path = bench.outputs / "REPORT_PUBLIC.json"
    data.write_json(path, {"protocol_sha256": protocol_sha256, "run_status": state, "models": results, "ranking": ranking})

    def write_table(out):
        with out.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle)
            writer.writerow(("cohort", "rank", "model", "completed_runs", "mean_iou", "sd_iou", "mean_dice",
                             "component_recall", "unmatched_per_image", "delta_vs_unet", "ci95_low", "ci95_high",
                             "mean_train_gpu_hours", "mean_inference_seconds_per_image", "pretraining_exposure"))
            for cohort in COHORTS:
                eligible = ranking[cohort]
                ordered = eligible + [name for name in results if name not in eligible]
                for name in ordered:
                    entry = results[name]
                    stats = entry["cohorts"][cohort]
                    paired = stats.get("paired_vs_unet") or {}
                    writer.writerow((cohort, eligible.index(name) + 1 if name in eligible else None,
                                     name, entry["completed_runs"], stats["mean_iou"]["mean"],
                                     stats["mean_iou"]["sd"], stats["mean_dice"]["mean"],
                                     stats["component_recall"]["mean"], stats["unmatched_per_image"]["mean"],
                                     paired.get("delta"), *paired.get("ci95", (None, None)),
                                     entry["train_gpu_hours"]["mean"], entry["seconds_per_image"]["mean"],
                                     ", ".join(stats["exposure"])))

    data.atomic_write(bench.outputs / "REPORT_PUBLIC.csv", write_table)
    print(path)


def parser():
    commands = argparse.ArgumentParser(description=__doc__)
    commands.add_argument("--config", default=ROOT / "pyproject.toml", type=Path)
    subcommands = commands.add_subparsers(dest="command", required=True)
    validate_parser = subcommands.add_parser("validate", help="inspect configuration and input availability")
    validate_parser.add_argument("--splits", type=Path, help="local checkout override")
    validate_parser.add_argument("--require-remote", action="store_true", help="fail if a remote input is unavailable")
    subcommands.add_parser("report", help="aggregate existing runs")
    for name in ("smoke", "train", "evaluate"):
        command = subcommands.add_parser(name)
        command.add_argument("--model", choices=MODEL_NAMES, required=True)
        command.add_argument("--seed", choices=(420, 67, 69), type=int, default=420, required=name != "smoke")
        command.add_argument("--device", default="cuda:0")
        if name != "smoke":
            command.add_argument("--fold", choices=range(1, 6), type=int, required=True)
        if name != "evaluate":
            command.add_argument("--microbatch", choices=(16, 8, 4, 2, 1), type=int, default=16)
            command.add_argument("--inference-batch", choices=(32, 16, 8, 4, 2, 1), type=int, default=32)
        if name == "train":
            command.add_argument("--resume", action="store_true")
    return commands


def main():
    args = parser().parse_args()
    try:
        bench = Benchmark(args.config)
        if args.command == "validate":
            return validate(bench, args)
        if args.command == "smoke":
            smoke(bench, args)
            return 0
        os.umask(0o077)
        if args.command == "report":
            report(bench, args)
            return 0

        from filelock import FileLock

        folder = bench.run_folder(args.model, args.fold, args.seed)
        folder.mkdir(parents=True, exist_ok=True)
        with FileLock(folder / ".run.lock", timeout=0):
            if args.command == "train" and not args.resume and (folder / "latest.pt").exists():
                raise ValueError("This run already has a checkpoint. Use --resume.")
            try:
                operation = train if args.command == "train" else evaluate
                operation(bench, args, folder)
            except Exception:
                if not (folder / "summary_public.json").is_file():
                    data.write_json(folder / "status.json", {"status": f"{args.command}_failed"})
                raise
        return 0
    except (ValueError, OSError) as error:
        print(f"mcseg-benchmark: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
