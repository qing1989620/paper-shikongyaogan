"""Evaluate trained SA-STF arms on fixed unseen target dates and controlled pairs."""

from __future__ import annotations

import argparse
import json
import math
from functools import partial
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from cache_sa_stf_lgc import LGCScene
from evaluate_sa_stf_refinement import write_csv
from run_flood_diagnostics import (
    StaticConditionCache, WORK, atomic_json, compute_metrics, diagnostic_scores,
    make_masks, reflectance, require_digest, sha, stable_seed, unpack,
)
from run_sa_stf_unified import spatial_interval
from sa_stf_adapter import predict
from sa_stf_counterfactual import ARMS, INPUTS, down, intervention, pair_spread, scale_target, up
from summarize_diagnostic_runs import flood_measurements, read_csv
from train_sa_stf_counterfactual import TEST_SCENES, cuda_settings, model_call, setup_model

ALL = ("published", *ARMS)
NAMESPACE = "sa_stf_trained_v1"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def published_or_trained(root, seed, arm):
    sampler = setup_model(arm, seed, with_loss=False)
    if arm == "published":
        stamp = sha(WORK / "checkpoints/external/sa_stf_lgc.pth")
    else:
        folder = root / f"seed{seed}" / arm
        complete = load(folder / "COMPLETE.json")
        checkpoint = folder / "checkpoint.pth"
        require_digest(checkpoint, complete["checkpoint_sha256"])
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
        sampler.model_x0.load_state_dict(weights, strict=True)
        stamp = complete["checkpoint_sha256"]
    sampler.eval()
    source = sampler.DDIM.__func__.__globals__
    source["tqdm"] = partial(source["tqdm"], disable=True)
    core = getattr(sampler.model_x0, "core", sampler.model_x0)
    return sampler, StaticConditionCache(core), stamp


def tiles(dataset):
    result = [i for i, (y, x) in enumerate(dataset.tiles) if y // 256 in (0, 3, 6, 9) and x // 256 % 2 == 0]
    if len(result) != 24:
        raise ValueError("The selected spatial grid must contain 24 tiles")
    return result


def probe(sampler, obs, truth, key):
    crop = slice(64, 192)
    cond = {k: obs[k][..., crop, crop].contiguous() for k in INPUTS}
    target = truth[..., crop, crop].contiguous()
    test_seed = stable_seed(key, 0, f"{NAMESPACE}_probe")
    rng = np.random.default_rng(test_seed)
    location = (int(rng.integers(7)), int(rng.integers(7)),
                int(rng.choice([2, 4, 6, 8])), int(rng.choice([2, 4, 6, 8])))
    source, same, swapped, fine_roi = intervention(cond, target, "equivalent", location)
    _, changed, adjusted, coarse_roi = intervention(cond, target, "observed", location)
    if any(not torch.equal(source[k], same[k]) for k in INPUTS):
        raise ValueError("The ambiguity pair has different model inputs")
    noise = torch.randn(target.shape, generator=torch.Generator(device=target.device).manual_seed(test_seed),
                        device=target.device)
    t = torch.full((1,), sampler.timesteps - 1, device=target.device, dtype=torch.long)
    p0, uncertainty = model_call(sampler, source["c1"] + noise, t, source)
    p1, _ = model_call(sampler, changed["c1"] + noise, t, changed)
    expected = down(adjusted - target) * 0.5
    estimated = down(p1[0] - p0[0]) * 0.5
    inside = coarse_roi.bool().expand_as(expected)
    error = estimated - expected
    directional = (estimated[inside] * expected[inside]).sum()
    oracle = pair_spread(target, swapped)
    roi = up(fine_roi).bool()
    high = roi & (oracle > 0.015)
    low = roi & (oracle <= 0.008)
    main = {
        "probe_seed": test_seed, "same_input_max_true_coarse_difference": float((down(swapped) - down(target)).abs().max()),
        "same_input_true_difference_rms": float((swapped - target).square().mean().sqrt() * 0.5),
        "ambiguity_pixels": int(high.sum()), "known_low_pixels": int(low.sum()),
        "true_signal_rms": float(expected[inside].square().mean().sqrt()),
        "observable_response_rmse": float(error[inside].square().mean().sqrt()),
        "outside_response_rmse": float(error[~inside].square().mean().sqrt()),
        "observable_gain": float(directional / expected[inside].square().sum()),
        "scale_log_mae_roi": None, "scale_log_mae_ambiguous": None,
        "scale_high_mean": None, "scale_low_mean": None,
    }
    if uncertainty is not None:
        gap = (uncertainty.log() - scale_target(oracle)).abs()
        main["scale_log_mae_roi"] = float(gap[roi].mean())
        if high.any():
            main["scale_log_mae_ambiguous"] = float(gap[high].mean())
            main["scale_high_mean"] = float(uncertainty[high].mean() * 0.5)
        if low.any():
            main["scale_low_mean"] = float(uncertainty[low].mean() * 0.5)
    return main


def evaluate(root, seed, arm):
    cuda_settings()
    sampler, cache, stamp = published_or_trained(root, seed, arm)
    folder = root / f"seed{seed}" / "evaluation" / arm
    folder.mkdir(parents=True, exist_ok=True)
    calls = [0]

    def count(_module, _args, _out):
        calls[0] += 1

    sampler.model_x0.register_forward_hook(count)
    rows, interventions = [], []
    test_inputs = {}
    with torch.inference_mode():
        for target, dates in TEST_SCENES.items():
            scene = LGCScene(dates)
            test_inputs.update(scene.source_sha256)
            loader = DataLoader(Subset(scene, tiles(scene)), batch_size=1, num_workers=0)
            for i, batch in enumerate(loader, start=1):
                key = batch["key"][0]
                obs, truth = unpack(batch, "cuda")
                noise = stable_seed(key, 0, NAMESPACE)
                cache.clear()
                cache.enabled = True
                calls[0] = 0
                pred = reflectance(predict(sampler, obs, noise)[0])
                if pred.shape != (256, 256, 6) or not np.isfinite(pred).all() or calls[0] != 50:
                    raise ValueError(f"Invalid real evaluation result for {arm}/{key}")
                target_array = reflectance(truth[0])
                masks = make_masks(batch, target_array)
                scores = compute_metrics(pred, target_array, ergas_ratio=1 / 16)
                scores.update(diagnostic_scores(pred, target_array, masks, None))
                rows.append({"key": key, "date": target, "repeat": 0, "noise_seed": noise, "nfe": 50,
                             **{k: v if math.isfinite(v) else None for k, v in scores.items()}})
                cache.clear()
                cache.enabled = False
                interventions.append({"key": key, "date": target, **probe(sampler, obs, truth, key)})
                print(f"{arm} {target} {i}/24 native draws and controlled pairs", flush=True)
    real, control = folder / "real.csv", folder / "interventions.csv"
    write_csv(real, rows)
    write_csv(control, interventions)
    atomic_json(folder / "COMPLETE.json", {
        "checkpoint_sha256": stamp, "real_count": len(rows), "control_count": len(interventions),
        "real_sha256": sha(real), "control_sha256": sha(control), "test_inputs_sha256": test_inputs,
        "steps": 50, "noise_namespace": NAMESPACE, "evaluator_sha256": sha(Path(__file__)),
    })


def average_optional(rows, key):
    vals = [float(item[key]) for item in rows if item[key] != ""]
    return fmean(vals) if vals else None


def verify_training(root, seed):
    folder = root / f"seed{seed}"
    schedules, sizes, shared_protocol = [], {}, None
    fields = ("step", "key", "row", "col", "noise_seed", "cell_row", "cell_col", "shift_y", "shift_x",
              "scheduled_case", "denoiser_calls")
    for arm in ARMS:
        out = folder / arm
        marker, plan = (load(out / n) for n in ("COMPLETE.json", "protocol.json"))
        for name, digest in (("protocol.json", "protocol_sha256"), ("training.csv", "training_sha256"),
                             ("checkpoint.pth", "checkpoint_sha256")):
            require_digest(out / name, marker[digest])
        history = read_csv(out / "training.csv")
        if (len(history) != marker["completed_steps"] or len(history) != plan["steps"]
                or sum(int(r["denoiser_calls"]) for r in history) != marker["total_denoiser_calls"]):
            raise ValueError("Incomplete paired training")
        schedules.append([tuple(row[field] for field in fields) for row in history])
        sizes[arm] = plan["parameters"]
        common = {k: v for k, v in plan.items() if k not in ("arm", "parameters")}
        if shared_protocol is None:
            shared_protocol = common
        if common != shared_protocol or plan["arm"] != arm or plan["seed"] != seed:
            raise ValueError("Training protocols differ")
    if any(s != schedules[0] for s in schedules[1:]) or len({sizes[a] for a in ARMS[2:]}) != 1:
        raise ValueError("Training updates or capacity are unpaired")
    return sizes


def summarize(root, seed):
    sizes = verify_training(root, seed)
    real, interventions = {}, {}
    directory = root / f"seed{seed}" / "evaluation"
    for arm in ALL:
        folder = directory / arm
        marker = load(folder / "COMPLETE.json")
        for path, field in (("real.csv", "real_sha256"), ("interventions.csv", "control_sha256")):
            require_digest(folder / path, marker[field])
        real[arm] = read_csv(folder / "real.csv")
        interventions[arm] = read_csv(folder / "interventions.csv")
        original = real["published"]
        if len(real[arm]) != 48 or len(interventions[arm]) != 48 or marker["steps"] != 50:
            raise ValueError("Incomplete evaluation")
        identity = ("key", "date", "noise_seed", "nfe", "local_cells", "event_pixels", "stable_pixels")
        if [tuple(row[f] for f in identity) for row in real[arm]] != [tuple(row[f] for f in identity) for row in original]:
            raise ValueError("Real metrics are not paired")
        controlled = ("key", "date", "probe_seed", "ambiguity_pixels", "known_low_pixels", "true_signal_rms")
        if [tuple(row[f] for f in controlled) for row in interventions[arm]] != [
            tuple(row[f] for f in controlled) for row in interventions["published"]
        ]:
            raise ValueError("Controlled target pairs differ between methods")

    aggregate, tests = [], []
    for date in TEST_SCENES:
        base = {r["key"]: float(r["rmse"]) for r in real["native_real"] if r["date"] == date}
        for arm in ALL:
            data = [r for r in real[arm] if r["date"] == date]
            m = flood_measurements(data, data, repeats=1)
            pair = {r["key"]: float(r["rmse"]) for r in data}
            lo, hi, _ = spatial_interval(pair, base)
            aggregate.append({
                "date": date, "arm": arm, "tiles": len(data), "mean_rmse": m["mean_rmse"],
                "delta_vs_native_real": fmean(pair[k] - base[k] for k in pair),
                "rmse_ci_low": lo, "rmse_ci_high": hi, "ssim": m["mean_ssim"],
                "boundary_f1": m["local_boundary_f1"] if m["local_cells"] else None,
                "event_pixels": m["event_pixels"],
                "event_rmse": m["event_rmse"] if m["event_pixels"] else None,
                "event_recall": m["event_recall"] if m["event_pixels"] else None,
                "stable_rmse": m["stable_rmse"] if m["stable_pixels"] else None,
            })
            paired = [r for r in interventions[arm] if r["date"] == date]
            values = {k: average_optional(paired, k) for k in (
                "observable_response_rmse", "outside_response_rmse", "observable_gain", "true_signal_rms",
                "scale_log_mae_roi", "scale_log_mae_ambiguous", "scale_high_mean", "scale_low_mean")}
            tests.append({"date": date, "arm": arm, "tiles": len(paired), **values,
                          "ambiguity_pixels": sum(int(r["ambiguity_pixels"]) for r in paired),
                          "max_same_input_coarse_diff": max(float(r["same_input_max_true_coarse_difference"]) for r in paired)})
    write_csv(directory / "real_summary.csv", aggregate)
    write_csv(directory / "controlled_summary.csv", tests)
    atomic_json(directory / "SUMMARY.json", {"seed": seed, "trainable_parameters": sizes, "real": aggregate, "controlled": tests})
    for row in aggregate:
        print(row["date"], row["arm"], f"{row['mean_rmse']:.7f}", f"{row['delta_vs_native_real']:+.7f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--arm", choices=ALL)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        summarize(args.out, args.seed)
    elif args.arm:
        evaluate(args.out, args.seed, args.arm)
    else:
        p.error("Choose an arm or --summarize")


if __name__ == "__main__":
    main()
