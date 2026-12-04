"""Compare output-only refinement with the same correction inside 50-step SA-STF."""

from __future__ import annotations

import argparse
import math
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from cache_sa_stf_lgc import LGCScene, SCENES
from evaluate_sa_stf_refinement import native_predictions, refiner_from_batch, scores, write_csv
from run_flood_diagnostics import (
    AUTHOR_HASH, WORK, StaticConditionCache, atomic_json, make_masks, reflectance, require_digest, sha, unpack,
)
from sa_stf_adapter import build, predict
from summarize_diagnostic_runs import flood_measurements, read_csv

LATE_CALLS = 5
INNER_STRENGTH = 0.25
MODEL_NAMES = ("original", "output_only", "inside_last_five")


def step_hook(state):
    def modify(_module, _args, output):
        state["calls"] += 1
        call = state["calls"]
        refiner = state["refiner"]
        if refiner is None or call <= 50 - LATE_CALLS:
            return output
        state["updated"] += 1
        prediction, *context = output
        strength = 1.0 if call == 50 else INNER_STRENGTH
        refined = refiner.interpolate(reflectance(prediction[0]), strength)
        spatial = np.ascontiguousarray((2 * refined - 1).transpose(2, 0, 1))
        amended = torch.from_numpy(spatial).to(device=prediction.device, dtype=prediction.dtype).unsqueeze(0)
        return (amended, *context)

    return modify


def evaluate(root, dates):
    require_digest(WORK / "checkpoints/external/sa_stf_lgc.pth", AUTHOR_HASH)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, _ = build("cuda")
    source = model.DDIM.__func__.__globals__
    source["tqdm"] = partial(source["tqdm"], disable=True)
    cache = StaticConditionCache(model.model_x0)
    cache.enabled = True
    state = {"calls": 0, "updated": 0, "refiner": None}
    model.model_x0.register_forward_hook(step_hook(state))
    out = root / "inloop"
    out.mkdir(parents=True, exist_ok=True)
    aggregate = []

    for target in dates:
        scene = LGCScene(SCENES[target])
        native, manifest = native_predictions(root, target, scene)
        indices = [i for i, (y, x) in enumerate(scene.tiles) if y // 256 in (0, 3, 6, 9) and x // 256 % 2 == 0]
        if len(indices) != 24:
            raise ValueError("Expected the prespecified 24-tile spatial grid")
        loader = DataLoader(Subset(scene, indices), batch_size=1, num_workers=0)
        ledger = []
        with torch.inference_mode():
            for n, batch in enumerate(loader, start=1):
                key = batch["key"][0]
                archived, seed, _ = native[key]
                original = np.load(archived, allow_pickle=False)
                obs, _ = unpack(batch, "cuda")
                cache.clear()
                if n == 1:
                    state.update(calls=0, updated=0, refiner=None)
                    baseline = reflectance(predict(model, obs, seed)[0])
                    if state["calls"] != 50 or state["updated"] or not np.array_equal(original, baseline):
                        raise ValueError(f"Unmodified trajectory differs from the archive for {key}")
                refiner = refiner_from_batch(batch)
                state.update(calls=0, updated=0, refiner=refiner)
                guided = reflectance(predict(model, obs, seed)[0])
                if state["calls"] != 50 or state["updated"] != LATE_CALLS or not np.isfinite(guided).all():
                    raise ValueError("Incorrect denoising budget or invalid output")
                truth = reflectance(batch["f1"][0])
                masks = make_masks(batch, truth)
                for mode, result in zip(MODEL_NAMES, (original, refiner.interpolate(original), guided), strict=True):
                    ledger.append({"key": key, "date": target, "model": mode, "noise_seed": seed, "nfe": 50,
                                   **scores(result, truth, masks, refiner)})
                print(f"{target} {n}/{len(indices)} late-step pairs", flush=True)
        path = out / f"{target}.csv"
        write_csv(path, ledger)
        atomic_json(out / f"{target}_COMPLETE.json", {
            "tiles": len(indices), "patched_calls": LATE_CALLS, "first_four_strength": INNER_STRENGTH,
            "last_strength": 1.0, "native_protocol_sha256": manifest, "checkpoint_sha256": AUTHOR_HASH,
            "per_tile_sha256": sha(path), "nfe": 50, "unmodified_first_tile_exact": True,
            "script_sha256": sha(Path(__file__)),
            "refinement_sha256": sha(WORK / "tools/stf_observation_refinement.py"),
        })
        saved = read_csv(path)
        for mode in MODEL_NAMES:
            items = [r for r in saved if r["model"] == mode]
            metrics = flood_measurements(items, items, repeats=1)
            aggregate.append({
                "date": target, "model": mode, "tiles": len(items), "mean_rmse": metrics["mean_rmse"],
                "boundary_f1": metrics["local_boundary_f1"], "event_recall": metrics["event_recall"],
                "event_pixels": metrics["event_pixels"], "stable_rmse": metrics["stable_rmse"],
                "stable_false_alarm_rate": metrics["stable_false_alarm_rate"],
                "mean_ssim": metrics["mean_ssim"], "nfe": 50,
            })
    if any(not math.isfinite(r["mean_rmse"]) for r in aggregate):
        raise ValueError("Non-finite RMSE")
    write_csv(out / "summary.csv", aggregate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dates", choices=tuple(SCENES), nargs="+", default=list(SCENES))
    args = parser.parse_args()
    evaluate(args.out, args.dates)


if __name__ == "__main__":
    main()
