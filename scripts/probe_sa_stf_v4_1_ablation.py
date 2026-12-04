"""Intervene on the frozen SA-STF v4.1 model using paired validation draws."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import math

import numpy as np
import torch

import run_sa_stf_training_benchmark as benchmark
from run_sa_stf_observed_change import config as baseline_config
from run_sa_stf_terminal_event import read_evaluation
from sa_stf_observed_change import ObservedChangeFramework
from sa_stf_terminal_event import diagnostic_with_sweep
from sa_stf_training_framework import CELL, down, up
from score_sa_stf_observed_change import dataset_scores

BASELINE = benchmark.ROOT / "work/results/research_2026/sa_stf_observed_change_20261128"
MODES = ("full", "deep_off", "decoder_off", "terminal_amplitude", "terminal_shifted")
QUANTILES = (0.125, 0.375, 0.625, 0.875)


def pilot_indices(dataset):
    groups = defaultdict(list)
    for i, path in enumerate(dataset.files):
        row = dataset.dates[path.stem]
        early, target, late = (datetime.fromisoformat(row[k]) for k in ("prev_date", "target_date", "next_date"))
        fraction = (target - early).days / (late - early).days
        with np.load(path, allow_pickle=False) as sample:
            c0, c1, c3 = (sample[k].astype(np.float32) for k in ("c0", "c1", "c3"))
        delta = c1 - (c0 + (c3 - c0) * fraction)
        # Tile ranking depends only on legal coarse observations and acquisition dates.
        magnitude = float((np.mean(delta**2))**0.5 / 2)
        groups[row["target_date"]].append((magnitude, path.stem, i))
    return [sorted(items)[int(q * len(items))][2] for _, items in sorted(groups.items()) for q in QUANTILES]


def shift_in_cells(x):
    b, c, h, w = x.shape
    cells = x.reshape(b, c, h // CELL, CELL, w // CELL, CELL)
    return cells.roll((CELL // 2, CELL // 2), dims=(3, 5)).reshape_as(x)


def stable_edge_errors(pred, truth, stable):
    error = pred - truth
    values = {}
    for axis in (0, 1):
        grad = np.mean(np.diff(error, axis=axis)**2, axis=-1)
        good = (stable[1:, :] & stable[:-1, :]) if axis == 0 else (stable[:, 1:] & stable[:, :-1])
        edge = (np.arange(1, error.shape[axis]) % CELL) == 0
        edge = edge[:, None] if axis == 0 else edge[None, :]
        for name, region in (("cell_edge", good & edge), ("cell_interior", good & ~edge)):
            values[f"{name}_count"] = values.get(f"{name}_count", 0) + int(region.sum())
            values[f"{name}_sse"] = values.get(f"{name}_sse", 0.0) + float(grad[region].sum())
    return values


def intervened_predictions(model, cache, obs, seed, calls):
    deepest = model.sampler.model_x0.image_fusion[-1]
    fusion, decoder = deepest.fusion, model.observation_decoder
    terminal = []

    def capture(_module, args):
        terminal[:] = [args[0]]

    def sample():
        cache.clear()
        calls.clear()
        result = model.sample(obs, seed)
        if len(calls) != 50 or not torch.isfinite(result).all():
            raise ValueError("Unexpected denoising calls or non-finite prediction")
        return result

    with decoder.register_forward_pre_hook(capture):
        full = sample()
    base = terminal[0]
    residual = full - base
    terminal_controls = (base + up(down(residual.double())).float(), base + shift_in_cells(residual))
    coarse = down(full.double())
    mean_error = max(float((down(prediction.double()) - coarse).abs().max()) for prediction in terminal_controls)
    if mean_error > 1e-6:
        raise ValueError(f"The location controls changed the final coarse mean: {mean_error}")

    try:
        deepest.fusion = fusion.original
        deep_off = sample()
        deepest.fusion = fusion
        model.observation_decoder = None
        decoder_off = sample()
    finally:
        deepest.fusion = fusion
        model.observation_decoder = decoder
        cache.clear()
    return (full, deep_off, decoder_off, *terminal_controls), mean_error


def run(out, scope):
    cfg = baseline_config()
    benchmark.cuda_settings()
    out.mkdir(parents=True, exist_ok=True)
    weights, digest = benchmark.arm_checkpoint(BASELINE, "observed_change", "LGC")
    archived = read_evaluation(benchmark, BASELINE / "observed_change/val")
    selected = []
    for domain in benchmark.DOMAINS:
        dataset = benchmark.Patches(domain, "val")
        ids = pilot_indices(dataset) if scope == "pilot" else range(len(dataset))
        selected.extend((domain, dataset, i) for i in ids)
    repeats = [0] if scope == "pilot" else cfg["validation_draws"]
    contract = {"split": "val", "scope": scope, "modes": MODES, "draws": repeats,
                "checkpoint_sha256": digest, "script_sha256": benchmark.sha(Path(__file__)),
                "keys": [f"{domain}/val/{ds.files[i].stem}" for domain, ds, i in selected]}
    config_path = out / "protocol.json"
    if config_path.exists() and benchmark.read(config_path) != {**contract, "modes": list(MODES)}:
        raise ValueError("The intervention ledger belongs to a different protocol")
    benchmark.write_json(config_path, contract)
    model = ObservedChangeFramework("observed_change", "cuda", cfg["author_schedule_epochs"],
                                    cfg["seed"], training=False).eval()
    model.load_denoiser_weights(torch.load(weights, map_location="cpu", weights_only=True))
    cache = benchmark.StaticConditionCache(model.sampler.model_x0)
    cache.enabled = True
    calls = []
    hook = model.sampler.model_x0.register_forward_hook(lambda *_: calls.append(1))
    path = out / "per_tile.csv"
    rows = benchmark.read_csv(path) if path.is_file() else []
    completed = defaultdict(set)
    for row in rows:
        completed[row["key"], int(row["repeat"])].add(row["mode"])
    expected = len(selected) * len(repeats)
    with torch.inference_mode():
        for domain, dataset, index in selected:
            sample, tensors, obs, truth = benchmark.batch(dataset, index)
            key = sample["key"]
            y = benchmark.reflectance(truth[0])
            masks = benchmark.make_masks(tensors, y)
            for repeat in repeats:
                previous = completed[key, repeat]
                if previous == set(MODES):
                    continue
                if previous:
                    raise ValueError(f"Incomplete paired intervention draw: {key}/{repeat}")
                seed = benchmark.stable_seed(key, repeat, benchmark.NOISE_NAMESPACE)
                predictions, mean_error = intervened_predictions(model, cache, obs, seed, calls)
                for mode, prediction in zip(MODES, predictions):
                    arr = benchmark.reflectance(prediction[0])
                    metrics = benchmark.compute_metrics(arr, y, ergas_ratio=1 / 16)
                    metrics.update(diagnostic_with_sweep(arr, y, masks, None))
                    metrics.update(stable_edge_errors(arr, y, masks[4]))
                    if mode == "full":
                        baseline = archived[key, str(repeat)]
                        if not math.isclose(metrics["rmse"], float(baseline["rmse"]), abs_tol=2e-7):
                            raise ValueError(f"v4.1 validation replay differs from the archived draw: {key}/{repeat}")
                    rows.append({"mode": mode, "key": key, "dataset": domain, "date": sample["date"],
                                 "repeat": repeat, "noise_seed": seed, "nfe": 50,
                                 "spatial_pixels": y.shape[0] * y.shape[1], "matched_mean_error": mean_error,
                                 **{k: v if math.isfinite(v) else None for k, v in metrics.items()}})
                if (len(rows) // len(MODES)) % (1 if scope == "pilot" else 8) == 0:
                    benchmark.write_csv(path, rows)
                    print(f"{scope}: {len(rows) // len(MODES)}/{expected} paired draws", flush=True)
    hook.remove()
    if len(rows) != expected * len(MODES):
        raise ValueError("The intervention journal is incomplete")
    benchmark.write_csv(path, rows)
    summary = []
    for domain in benchmark.DOMAINS:
        for mode in MODES:
            subset = [r for r in rows if (r["dataset"], r["mode"]) == (domain, mode)]
            edges = {}
            for area in ("cell_edge", "cell_interior"):
                count = sum(int(r[f"{area}_count"]) for r in subset)
                sse = sum(float(r[f"{area}_sse"]) for r in subset)
                edges[f"stable_{area}_gradient_rmse"] = math.sqrt(sse / count) if count else None
            summary.append({"dataset": domain, "mode": mode, "draws": len(subset),
                            **dataset_scores(subset, cfg["stable_false_alarm_limit"]), **edges})
    benchmark.write_csv(out / "summary.csv", summary)
    benchmark.write_json(out / "COMPLETE.json", {"scope": scope, "draws": expected, "modes": MODES,
                            "ledger_sha256": benchmark.sha(path), "summary_sha256": benchmark.sha(out / "summary.csv"),
                            "completed_cst": benchmark.now()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scope", choices=("pilot", "full"), required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    run(args.out, args.scope)
