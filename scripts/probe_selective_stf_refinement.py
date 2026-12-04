"""Separate the observed event benefit from global and stable-area costs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader

from cache_sa_stf_lgc import LGCScene, SCENES
from evaluate_sa_stf_refinement import (
    native_predictions, paired_block_interval, refiner_from_batch, scores, write_csv,
)
from run_flood_diagnostics import WORK, atomic_json, make_masks, reflectance, sha
from stf_observation_refinement import box, expand, lift, norm, zero_mean
from summarize_diagnostic_runs import flood_measurements, read_csv

MODES = ("original", "detail_only", "transient_mean", "transient_detail",
         "transient_displaced", "stable_anchor_detail", "combined")


def stable_anchor_update(refiner, pred, fraction):
    """Restore anchor texture only where both anchors and coarse evidence agree."""
    def lowpass(x):
        return gaussian_filter(x, (1.6, 1.6, 0), mode="reflect")

    low_early, low_late, low_pred = (lowpass(x) for x in (refiner.early, refiner.late, pred))
    early = refiner.early - low_early
    late = refiner.late - low_late
    expected = (1 - fraction) * early + fraction * late
    expected_low = (1 - fraction) * low_early + fraction * low_late
    agreement = np.maximum(0, 1 - norm(early - late) / (norm(early) + norm(late) + 0.001))
    still = np.exp(-(norm(low_early - low_late) / 0.035)**2)
    resembles = np.exp(-(norm(low_pred - expected_low) / 0.045)**2)
    no_detectable_coarse_event = np.exp(-(expand(norm(refiner.target_change)) / 0.028)**2)
    trust = 0.65 * agreement * still * resembles * no_detectable_coarse_event
    return zero_mean(trust * (expected - (pred - low_pred)))


def selective_outputs(refiner, pred, fraction):
    signal = norm(refiner.target_change)
    # Anchor agreement alone cannot establish an event. Demand both sources of evidence.
    stable_fraction = box(np.exp(-(norm(refiner.early - refiner.late) / 0.025)**2))
    event_strength = np.clip((signal - 0.025) / 0.025, 0, 1) * stable_fraction
    event_mean = lift(event_strength * box(refiner.mean_update(pred, calibrated=True)))
    detail = refiner.detail_update(pred)
    transient = pred + event_mean + expand(event_strength) * detail
    stable_update = stable_anchor_update(refiner, pred, fraction)
    return {
        "original": pred,
        "detail_only": pred + detail,
        "transient_mean": pred + event_mean,
        "transient_detail": transient,
        "transient_displaced": pred + event_mean + expand(event_strength) * refiner.detail_update(pred, displaced=True),
        "stable_anchor_detail": pred + stable_update,
        "combined": transient + stable_update,
    }


def run(root, dates):
    folder = root / "selective"
    folder.mkdir(parents=True, exist_ok=True)
    summary = []
    for target in dates:
        scene = LGCScene(SCENES[target])
        pairs, native_sha = native_predictions(root, target, scene)
        ledger = []
        largest_mean_delta = 0.0
        for i, batch in enumerate(DataLoader(scene, batch_size=1, num_workers=0), start=1):
            key = batch["key"][0]
            path, seed, _ = pairs[key]
            pred = np.load(path, allow_pickle=False)
            refiner = refiner_from_batch(batch)
            before, after = batch["gaps"][0].tolist()
            outputs = selective_outputs(refiner, pred, before / (before + after))
            for a, b in (("original", "detail_only"), ("original", "stable_anchor_detail"),
                         ("transient_mean", "transient_detail"), ("transient_mean", "transient_displaced"),
                         ("transient_mean", "combined")):
                difference = float(np.max(np.abs(box(outputs[a]) - box(outputs[b]))))
                if difference > 2e-6:
                    raise ValueError(f"Equal-mean control violated for {key} {a}/{b}")
                largest_mean_delta = max(largest_mean_delta, difference)
            truth = reflectance(batch["f1"][0])
            masks = make_masks(batch, truth)
            for mode, result in outputs.items():
                ledger.append({"key": key, "date": target, "model": mode, "noise_seed": seed, "nfe": 50,
                               **scores(result, truth, masks, refiner)})
            if i % 20 == 0:
                print(f"{target} {i}/{len(scene)} selective pairs", flush=True)
        path = folder / f"{target}.csv"
        write_csv(path, ledger)
        atomic_json(folder / f"{target}_COMPLETE.json", {
            "cases": len(scene), "nfe": 50, "modes": list(MODES), "native_protocol_sha256": native_sha,
            "max_equal_mean_difference": largest_mean_delta, "per_patch_sha256": sha(path),
            "code_sha256": sha(Path(__file__)), "refinement_sha256": sha(WORK / "tools/stf_observation_refinement.py"),
        })
        rows = read_csv(path)
        by_mode = {mode: [item for item in rows if item["model"] == mode] for mode in MODES}
        raw = by_mode["original"]
        base = {row["key"]: float(row["rmse"]) for row in raw}
        pairing = [(row["key"], row["noise_seed"]) for row in raw]
        for mode, items in by_mode.items():
            if [(row["key"], row["noise_seed"]) for row in items] != pairing or len(items) != 120:
                raise ValueError(f"Invalid selective pairs for {target}/{mode}")
            metric = flood_measurements(items, items, repeats=1)
            delta = np.array([float(r["rmse"]) - base[r["key"]] for r in items])
            lo, hi = paired_block_interval(items, base)
            summary.append({
                "date": target, "model": mode, "tiles": len(items), "mean_rmse": metric["mean_rmse"],
                "delta_rmse": float(delta.mean()), "rmse_ci_low": lo, "rmse_ci_high": hi,
                "tiles_improved": int(np.sum(delta < 0)), "mean_ssim": metric["mean_ssim"],
                "boundary_f1": metric["local_boundary_f1"], "local_detail_rmse": metric["local_detail_rmse"],
                "event_rmse": metric["event_rmse"], "event_recall": metric["event_recall"],
                "event_pixels": metric["event_pixels"], "stable_rmse": metric["stable_rmse"],
                "stable_false_alarm_rate": metric["stable_false_alarm_rate"],
            })
    write_csv(folder / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dates", choices=tuple(SCENES), nargs="+", default=list(SCENES))
    args = parser.parse_args()
    run(args.out, args.dates)


if __name__ == "__main__":
    main()
