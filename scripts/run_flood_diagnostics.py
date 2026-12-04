"""Same-tile SA-STF and STFDiff diagnostics on the exposed LGC flood scene."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_dilation, binary_erosion
from torch.utils.data import DataLoader

from i10_probe import MANIFEST_SHA256, ROOT, require_digest

WORK = ROOT / "work"
sys.path.insert(0, str(WORK / "tools"))
from benchmark_metrics import compute_metrics
from research_methods_2026 import ResearchModel
from train_research_2026 import Patches, alphas, atomic_json, sample, sha, stable_seed, unpack

MODELS = {"sa_stf": 50, "stfdiff_1": 1, "stfdiff_10": 10}
AUTHOR_HASH = "19b45ad52c471931d2519daaa47a0ea8e2831754b159dbe0e61c9ce0b49ac3c8"
STFDIFF_HASH = "cde34c70a45e8252a695c65de09ed38c41bcaa3c53ab69de4f2546ac87f7a1b3"
DATES = ("2004-12-28", "2005-01-13", "2005-01-29")
CELL = 16
COARSE_CHANGE = 0.03
FINE_CHANGE = 0.06
STABLE_ANCHORS = 0.02
STABLE_TARGET = 0.02
COARSE_FIT = 0.02
DETAIL_ERROR = 0.03
MIXED_PIXELS = 16
BOUNDARY_RADIUS = 2
SEED_NAMESPACE = "common_flood_v1"


class StaticConditionCache:
    """Reuse the native image-only branch for the same observation tensors."""

    def __init__(self, model):
        self.enabled = False
        self.entries = []
        for layer in (*model.image_downs, *model.image_fusion):
            layer.forward = self.wrap(layer.forward)

    def wrap(self, forward):
        entries = {}
        self.entries.append(entries)

        def cached(*args):
            if not self.enabled:
                return forward(*args)
            key = tuple(id(tensor) for tensor in args)
            if key not in entries:
                # Keep inputs alive so their ids cannot be reused.
                entries[key] = (args, forward(*args))
            return entries[key][1]

        return cached

    def clear(self):
        for entries in self.entries:
            entries.clear()


def reflectance(chw):
    return (chw.detach().permute(1, 2, 0).cpu().numpy() + 1.0) * 0.5


def cell_reduce(x, operation):
    h, w, *tail = x.shape
    return getattr(x.reshape(h // CELL, CELL, w // CELL, CELL, *tail), operation)(axis=(1, 3))


def expand_cells(x):
    return x.repeat(CELL, axis=0).repeat(CELL, axis=1)


def rms(x):
    return np.sqrt(np.mean(np.square(x), axis=-1))


def make_masks(batch, truth):
    a = {k: reflectance(batch[k][0]) for k in ("f0", "f3", "c0", "c1", "c3")}
    before, after = batch["gaps"][0].tolist()
    t = before / (before + after)
    fine_interp = (1 - t) * a["f0"] + t * a["f3"]
    coarse_delta = a["c1"] - ((1 - t) * a["c0"] + t * a["c3"])
    coarse_strength = rms(cell_reduce(coarse_delta, "mean"))
    coarse_active = coarse_strength >= COARSE_CHANGE
    fine_delta = truth - fine_interp
    fine_change = rms(fine_delta) >= FINE_CHANGE
    n_changed = cell_reduce(fine_change, "sum")
    cells = coarse_active & (n_changed >= MIXED_PIXELS) & (n_changed <= CELL**2 - MIXED_PIXELS)
    anchor_agreement = rms(a["f0"] - a["f3"]) <= STABLE_ANCHORS
    anchor0_distance = rms(truth - a["f0"])
    anchor3_distance = rms(truth - a["f3"])
    transient = (
        expand_cells(coarse_active) & anchor_agreement & fine_change
        & (np.minimum(anchor0_distance, anchor3_distance) >= FINE_CHANGE)
    )
    stable = (
        expand_cells(coarse_strength <= STABLE_TARGET) & anchor_agreement
        & (np.maximum(anchor0_distance, anchor3_distance) <= STABLE_TARGET)
        & (rms(fine_delta) <= STABLE_TARGET)
    )
    return fine_interp, fine_change, cells, transient, stable


def boundary(mask):
    return mask & ~binary_erosion(mask)


def diagnostic_scores(pred, truth, masks, saf):
    fine_interp, changed, cells, transient, stable = masks
    local = expand_cells(cells)
    predicted_change = rms(pred - fine_interp)
    detected = predicted_change >= FINE_CHANGE
    error = pred - truth
    per_pixel_mse = np.mean(error**2, axis=-1)
    means = cell_reduce(error, "mean")
    detail = error - expand_cells(means)
    detail_mse = cell_reduce(np.mean(detail**2, axis=-1), "mean")
    means_mse = rms(means)**2
    wrong_place = cell_reduce(detected & ~changed, "sum")
    missed_place = cell_reduce(changed & ~detected, "sum")
    fit = cells & (means_mse <= COARSE_FIT**2)
    edge_region = local.copy()
    r = BOUNDARY_RADIUS
    edge_region[:r] = edge_region[-r:] = False
    edge_region[:, :r] = edge_region[:, -r:] = False
    pred_edge, true_edge = boundary(detected), boundary(changed)
    grid = np.arange(-r, r + 1)
    disk = grid[:, None]**2 + grid[None, :]**2 <= r**2
    values = {
        "local_cells": int(cells.sum()),
        "local_coarse_error_cell_mse_sum": float(means_mse[cells].sum()),
        "local_detail_error_cell_mse_sum": float(detail_mse[cells].sum()),
        "local_coarse_fit_cells": int(fit.sum()),
        "local_coarse_fit_high_detail_error_cells": int((fit & (detail_mse >= DETAIL_ERROR**2)).sum()),
        "local_coarse_fit_missed_and_extra_cells": int(
            (fit & (wrong_place >= MIXED_PIXELS) & (missed_place >= MIXED_PIXELS)).sum()
        ),
        "local_true_positive": int((local & changed & detected).sum()),
        "local_false_positive": int((local & ~changed & detected).sum()),
        "local_false_negative": int((local & changed & ~detected).sum()),
        "local_true_boundary": int((edge_region & true_edge).sum()),
        "local_pred_boundary": int((edge_region & pred_edge).sum()),
        "local_true_boundary_hit": int((edge_region & true_edge & binary_dilation(pred_edge, structure=disk)).sum()),
        "local_pred_boundary_hit": int((edge_region & pred_edge & binary_dilation(true_edge, structure=disk)).sum()),
        "event_pixels": int(transient.sum()),
        "event_error_pixel_mse_sum": float(per_pixel_mse[transient].sum()),
        "event_recalled_pixels": int((transient & detected).sum()),
        "event_below_half_threshold_pixels": int((transient & (predicted_change < FINE_CHANGE / 2)).sum()),
        "stable_pixels": int(stable.sum()),
        "stable_error_pixel_mse_sum": float(per_pixel_mse[stable].sum()),
        "stable_false_alarm_pixels": int((stable & detected).sum()),
    }
    if saf is not None:
        votes = expand_cells(saf)
        values["event_saf_stable_vote_sum"] = float(votes[transient].sum())
        values["event_saf_stable_majority_pixels"] = int((transient & (votes >= 0.5)).sum())
        values["event_saf_stable_majority_low_response_pixels"] = int(
            (transient & (votes >= 0.5) & (predicted_change < FINE_CHANGE / 2)).sum()
        )
    return values


def author_runner(device):
    from sa_stf_adapter import build, predict

    net, audit = build(device)
    source = net.DDIM.__func__.__globals__
    source["tqdm"] = partial(source["tqdm"], disable=True)
    cache = StaticConditionCache(net.model_x0)
    state = {"calls": 0, "attention": [], "saf": None}

    def count_calls(_module, _args, _output):
        state["calls"] += 1

    def capture_saf(_module, _args, output):
        if state["saf"] is not None:
            return
        attention = state["attention"]
        attention.append(output)
        if len(attention) == 5:
            # Match the tensor order and channel-wise comparison in Space_Fusion.
            coarse, _, _, early, late = attention
            stable = (late - early).square() < torch.minimum((coarse - early).square(), (coarse - late).square())
            state["saf"] = stable[0].float().mean(dim=0).cpu().numpy()
            attention.clear()

    net.model_x0.register_forward_hook(count_calls)
    net.model_x0.image_fusion[-1].fusion.attention.register_forward_hook(capture_saf)

    def reset(use_cache):
        cache.clear()
        cache.enabled = use_cache
        state.update(calls=0, attention=[], saf=None)

    def infer(obs, seed):
        state["calls"] = 0
        pred = predict(net, obs, seed)
        if state["calls"] != 50 or state["saf"] is None or state["saf"].shape != (16, 16):
            raise RuntimeError("Unexpected native SA-STF call count or SAF feature size")
        return pred, state["saf"]

    return infer, reset, audit


def write_outputs(out, dataset):
    rows = []
    for path in dataset.files:
        rows.extend(json.loads((out / "tiles" / f"{path.stem}.json").read_text(encoding="utf-8")))
    with (out / "per_patch.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=tuple(MODELS))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = Patches("LGC", "test")
    require_digest(dataset.manifest, MANIFEST_SHA256)
    if len(dataset) != 120 or {p.stem for p in dataset.files} != dataset.dates.keys():
        raise ValueError("The entire frozen LGC flood split is required")
    for path in dataset.files:
        row = dataset.dates[path.stem]
        if tuple(row[k] for k in ("prev_date", "target_date", "next_date")) != DATES:
            raise ValueError(f"Unexpected dates for {path}")
        require_digest(path, row["sha256"])

    out = args.out.resolve() / args.model
    if out.is_relative_to((WORK / "runs").resolve()):
        raise ValueError("Use a separate results directory")
    for dirname in ("tiles", "predictions"):
        (out / dirname).mkdir(parents=True, exist_ok=True)

    author = args.model == "sa_stf"
    steps = MODELS[args.model]
    author_source = ROOT / "docs/audit/sa_stf_protocol_from_supplement.json"
    author_dates = json.loads(author_source.read_text(encoding="utf-8"))
    if author_dates["LGC_our_test_target_is_author_training_fine"]:
        raise ValueError("Author training date overlaps this target")
    if author:
        checkpoint = WORK / "checkpoints/external/sa_stf_lgc.pth"
        require_digest(checkpoint, AUTHOR_HASH)
        infer, reset, audit = author_runner(args.device)
        audit["author_published_training_fine_date_overlap"] = False
        audit["source_files_sha256"] = {
            name: sha(WORK / "repos/SA-STF/Diffusion" / name)
            for name in ("Model.py", "diffusion_res.py")
        }
    else:
        checkpoint = WORK / "runs/base/best.pth"
        require_digest(checkpoint, STFDIFF_HASH)
        model = ResearchModel("base", 42)
        model.load_shared_checkpoint(checkpoint)
        model.to(args.device).eval()
        alpha = alphas(args.device)

        def infer(obs, seed):
            return sample(model, obs, alpha, seed, steps=steps, eta=0.0), None

        audit = None

    specification = {
        "model": args.model, "steps": steps, "eta": 0.0, "precision": "float32", "tf32": False,
        "device": args.device, "torch": str(torch.__version__), "repeats": args.repeats,
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(), "checkpoint_sha256": sha(checkpoint),
        "manifest_sha256": MANIFEST_SHA256, "patches": len(dataset), "dates": list(DATES),
        "roi": "top-left 2560x3072, 120 non-overlapping 256 x 256 tiles",
        "scene": "previously exposed LGC flood development scene",
        "seed_namespace": SEED_NAMESPACE, "author_protocol_sha256": sha(author_source),
        "author_adapter_audit": audit, "author_condition_cache_audit": None,
        "prediction_archive": "repeat 0, exact float32 reflectance; SAF per-cell stable channel fraction for SA-STF",
        "spatial_scale": "aligned 16x16 box averages on resampled grid",
        "thresholds": {
            "coarse_change_rms": COARSE_CHANGE, "fine_change_rms": FINE_CHANGE,
            "stable_anchor_rms": STABLE_ANCHORS, "stable_target_rms": STABLE_TARGET,
            "coarse_error_rms_fit": COARSE_FIT, "detail_error_rms": DETAIL_ERROR,
            "min_mixed_cell_pixels_per_class": MIXED_PIXELS, "boundary_tolerance_px": BOUNDARY_RADIUS,
        },
        "script_sha256": sha(Path(__file__)),
    }
    loader = DataLoader(dataset, batch_size=1, num_workers=0)
    protocol_path = out / "protocol.json"
    with torch.inference_mode():
        if author:
            cache_audit = []
            for index in (0, 61):
                pilot = torch.utils.data.default_collate([dataset[index]])
                obs, _ = unpack(pilot, args.device)
                key = pilot["key"][0]
                seed = stable_seed(key, 0, SEED_NAMESPACE)
                reset(False)
                native, native_saf = infer(obs, seed)
                reset(True)
                cached, cached_saf = infer(obs, seed)
                if not torch.equal(native, cached) or not np.array_equal(native_saf, cached_saf):
                    raise RuntimeError(f"Static-condition caching failed exact parity on {key}")
                cache_audit.append({"key": key, "noise_seed": seed, "bitwise_equal": True, "calls_per_draw": 50})
                print(f"Author cache parity passed on {key}", flush=True)
            reset(False)
            specification["author_condition_cache_audit"] = cache_audit
        if protocol_path.exists():
            if json.loads(protocol_path.read_text(encoding="utf-8")) != specification:
                raise ValueError("Protocol changed for the requested result path")
        else:
            atomic_json(protocol_path, specification)

        for index, batch in enumerate(loader, start=1):
            key = batch["key"][0]
            stem = key.rsplit("/", 1)[-1]
            record = out / "tiles" / f"{stem}.json"
            if record.exists():
                continue
            obs, gt = unpack(batch, args.device)
            truth = reflectance(gt[0])
            masks = make_masks(batch, truth)
            if author:
                reset(True)
            rows = []
            for repeat in range(args.repeats):
                seed = stable_seed(key, repeat, SEED_NAMESPACE)
                started = time.monotonic()
                prediction, saf = infer(obs, seed)
                pred = reflectance(prediction[0])
                elapsed = time.monotonic() - started
                if pred.shape != truth.shape or not np.isfinite(pred).all():
                    raise ValueError(f"Invalid prediction for {key}/{repeat}")
                metrics = compute_metrics(pred, truth, ergas_ratio=1 / CELL)
                row = {"key": key, "date": batch["date"][0], "repeat": repeat, "noise_seed": seed,
                       "elapsed_seconds": elapsed}
                row.update({k: v if math.isfinite(v) else None for k, v in metrics.items()})
                row.update(diagnostic_scores(pred, truth, masks, saf))
                rows.append(row)
                if repeat == 0:
                    np.save(out / "predictions" / f"{stem}.npy", pred, allow_pickle=False)
                    if saf is not None:
                        np.save(out / "predictions" / f"{stem}_saf.npy", saf, allow_pickle=False)
            atomic_json(record, rows)
            print(f"{args.model} {index}/{len(dataset)} {key} "
                  f"{sum(r['elapsed_seconds'] for r in rows):.2f}s inference", flush=True)

    n = write_outputs(out, dataset)
    if n != len(dataset) * args.repeats:
        raise ValueError("Incomplete prediction ledger")
    atomic_json(out / "COMPLETE.json", {
        "predictions": n, "protocol_sha256": sha(protocol_path), "per_patch_sha256": sha(out / "per_patch.csv")
    })


if __name__ == "__main__":
    main()
