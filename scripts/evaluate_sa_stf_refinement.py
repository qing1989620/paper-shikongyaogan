"""Score native SA-STF and observation refinements on identical paired LGC draws."""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from cache_sa_stf_lgc import FLOOD_ARCHIVE, LGCScene, SCENES
from run_flood_diagnostics import (
    AUTHOR_HASH, DATES, MODELS, SEED_NAMESPACE, STFDIFF_HASH, atomic_json, compute_metrics, diagnostic_scores,
    make_masks, reflectance, require_digest, sha, stable_seed,
)
from stf_observation_refinement import INPUTS, MODES, ObservationRefiner, box, norm
from summarize_diagnostic_runs import flood_measurements, read_csv


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def native_predictions(root, target, scene, backbone="sa_stf"):
    if target == DATES[1]:
        folder = FLOOD_ARCHIVE.parent / backbone
        done = load_json(folder / "COMPLETE.json")
        require_digest(folder / "protocol.json", done["protocol_sha256"])
        require_digest(folder / "per_patch.csv", done["per_patch_sha256"])
        metrics = {r["key"]: r for r in read_csv(folder / "per_patch.csv") if r["repeat"] == "0"}
        index = {key: (folder / "predictions" / f"{key.rsplit('/', 1)[-1]}.npy",
                       int(row["noise_seed"]), float(row["rmse"])) for key, row in metrics.items()}
        steps_key = "steps"
    elif backbone == "sa_stf":
        folder = root / "native" / target
        done = load_json(folder / "COMPLETE.json")
        require_digest(folder / "protocol.json", done["protocol_sha256"])
        native_protocol = load_json(folder / "protocol.json")
        if native_protocol["sources"] != scene.source_sha256:
            raise ValueError("Native predictions were generated on different inputs")
        index = {}
        for r in done["predictions"]:
            if r["repeat"] != 0:
                continue
            path = folder / r["file"]
            require_digest(path, r["sha256"])
            index[r["key"]] = (path, r["seed"], None)
        steps_key = "native_steps"
    else:
        raise ValueError("The transfer control uses the archived flood predictions")
    protocol = load_json(folder / "protocol.json")
    checkpoint_hash = AUTHOR_HASH if backbone == "sa_stf" else STFDIFF_HASH
    if (len(index) != len(scene) or protocol["dates"] != list(scene.dates)
            or protocol[steps_key] != MODELS[backbone] or protocol["checkpoint_sha256"] != checkpoint_hash
            or protocol["seed_namespace"] != SEED_NAMESPACE):
        raise ValueError("Native weights, noise or grid do not match")
    return index, done["protocol_sha256"]


def refiner_from_batch(batch):
    before, after = batch["gaps"][0].tolist()
    return ObservationRefiner({k: reflectance(batch[k][0]) for k in INPUTS}, before / (before + after))


def scores(pred, truth, masks, refiner):
    out = compute_metrics(pred, truth, ergas_ratio=1 / 16)
    out.update(diagnostic_scores(pred, truth, masks, None))
    out["coarse_observation_error"] = float(
        np.mean(norm(box(pred) - refiner.anchor_mean - refiner.target_change)**2)**0.5
    )
    out["out_of_range_fraction"] = float(np.mean((pred < 0) | (pred > 1)))
    return {k: v if math.isfinite(v) else None for k, v in out.items()}


def write_csv(path, rows):
    with path.with_suffix(".tmp").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def evaluate(root, target, backbone):
    scene = LGCScene(SCENES[target])
    index, protocol_sha = native_predictions(root, target, scene, backbone)
    rows = []
    max_mean_difference = 0.0
    for number, batch in enumerate(DataLoader(scene, batch_size=1, num_workers=0), start=1):
        key = batch["key"][0]
        path, seed, archived_rmse = index[key]
        if seed != stable_seed(key, 0, SEED_NAMESPACE):
            raise ValueError(f"Unpaired seed for {key}")
        pred = np.load(path, allow_pickle=False)
        if pred.shape != (256, 256, 6) or not np.isfinite(pred).all():
            raise ValueError(f"Invalid native prediction for {key}")
        start = time.monotonic()
        refiner = refiner_from_batch(batch)
        outputs = refiner.matched_outputs(pred)
        refinement_seconds = time.monotonic() - start
        mean = box(outputs["calibrated_mean"])
        for mode in ("dual_anchor_detail", "displaced_detail"):
            difference = float(np.max(np.abs(mean - box(outputs[mode]))))
            if difference > 2.0e-6:
                raise ValueError(f"Coarse mean changed in detail control for {key}/{mode}: {difference}")
            max_mean_difference = max(max_mean_difference, difference)
        truth = reflectance(batch["f1"][0])
        masks = make_masks(batch, truth)
        for mode, result in outputs.items():
            values = scores(result, truth, masks, refiner)
            if mode == "original" and archived_rmse is not None and abs(values["rmse"] - archived_rmse) > 1e-9:
                raise ValueError(f"Archived baseline inputs or prediction changed for {key}")
            rows.append({"key": key, "date": target, "repeat": 0, "noise_seed": seed, "model": mode,
                         "all_variants_refinement_seconds": refinement_seconds, **values})
        if number % 20 == 0:
            print(f"{target} {number}/{len(scene)} paired tiles", flush=True)
    out = paired_folder(root, backbone)
    out.mkdir(parents=True, exist_ok=True)
    ledger = out / f"{target}.csv"
    write_csv(ledger, rows)
    atomic_json(out / f"{target}_COMPLETE.json", {
        "predictions": len(rows), "native_checkpoints_equal": True, "native_protocol_sha256": protocol_sha,
        "input_source_sha256": scene.source_sha256, "ledger_sha256": sha(ledger),
        "script_sha256": sha(Path(__file__)), "algorithm_sha256": sha(Path(__file__).resolve().parents[1] /
             "work/tools/stf_observation_refinement.py"),
        "modes": list(MODES), "max_detail_vs_calibrated_coarse_mean_diff": max_mean_difference,
    })


def paired_block_interval(rows, original):
    groups = defaultdict(list)
    for row in rows:
        stem = row["key"].rsplit("/", 1)[-1]
        y, x = (int(field[1:]) for field in stem.split("_")[-2:])
        groups[y // 512, x // 512].append(float(row["rmse"]) - original[row["key"]])
    diffs = np.array([np.mean(deltas) for deltas in groups.values()])
    rng = np.random.default_rng(20261126)
    samples = rng.choice(diffs, (5000, len(diffs)), replace=True).mean(axis=1)
    return [float(x) for x in np.quantile(samples, (0.025, 0.975))]


def paired_folder(root, backbone):
    return root / "paired" if backbone == "sa_stf" else root / "transfer" / backbone


def summarize(root, dates, backbone):
    summary_rows = []
    for target in dates:
        csv_path = paired_folder(root, backbone) / f"{target}.csv"
        complete = load_json(csv_path.with_name(f"{target}_COMPLETE.json"))
        require_digest(csv_path, complete["ledger_sha256"])
        rows = read_csv(csv_path)
        by_model = {name: [r for r in rows if r["model"] == name] for name in MODES}
        reference = by_model["original"]
        pairs = {(r["key"], r["noise_seed"]) for r in reference}
        if len(pairs) != 120 or len(rows) != 120 * len(MODES) or complete["predictions"] != len(rows):
            raise ValueError("Incomplete paired ledger")
        original = {r["key"]: float(r["rmse"]) for r in reference}
        for mode, items in by_model.items():
            if {(r["key"], r["noise_seed"]) for r in items} != pairs or len(items) != len(pairs):
                raise ValueError(f"Mismatched prediction pairs for {target}/{mode}")
            m = flood_measurements(items, items, repeats=1)
            delta = [float(r["rmse"]) - original[r["key"]] for r in items]
            ci = paired_block_interval(items, original)
            summary_rows.append({
                "date": target, "model": mode, "tiles": len(items),
                "mean_rmse": m["mean_rmse"], "delta_rmse": float(np.mean(delta)),
                "rmse_ci_low": ci[0], "rmse_ci_high": ci[1], "tiles_improved": sum(x < 0 for x in delta),
                "mean_ssim": m["mean_ssim"], "sam_rad": m["mean_sam_rad"],
                "boundary_f1": m["local_boundary_f1"], "local_cells": m["local_cells"],
                "detail_rmse": m["local_detail_rmse"], "coarse_error_rmse": m["local_coarse_error_rmse"],
                "event_rmse": m["event_rmse"], "event_recall": m["event_recall"], "event_pixels": m["event_pixels"],
                "stable_rmse": m["stable_rmse"], "stable_false_alarm_rate": m["stable_false_alarm_rate"],
                "coarse_observation_error": float(np.mean([float(r["coarse_observation_error"]) for r in items])),
                "out_of_range_fraction": float(np.mean([float(r["out_of_range_fraction"]) for r in items])),
            })
    out = root if backbone == "sa_stf" else paired_folder(root, backbone)
    write_csv(out / "summary.csv", summary_rows)
    atomic_json(out / "summary.json", {
        "dates": list(dates), "rows": summary_rows, "paired_unit": "512 x 512 spatial block",
        "backbone": backbone, "nfe": MODELS[backbone],
    })
    return summary_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dates", choices=tuple(SCENES), nargs="+", default=list(SCENES))
    parser.add_argument("--backbone", choices=tuple(MODELS), default="sa_stf")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if args.summarize:
        summarize(args.out, args.dates, args.backbone)
        return
    for target in args.dates:
        evaluate(args.out, target, args.backbone)


if __name__ == "__main__":
    main()
