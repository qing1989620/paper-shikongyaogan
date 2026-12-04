"""Run the frozen same-checkpoint SA-STF comparison on LGC and CIA."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from cache_sa_stf_lgc import AUTHOR_PROTOCOL, LGCScene, SCENES
from evaluate_sa_stf_refinement import native_predictions, refiner_from_batch, scores, write_csv
from probe_selective_stf_refinement import selective_outputs
from run_flood_diagnostics import (
    AUTHOR_HASH, ROOT, SEED_NAMESPACE, WORK, Patches, StaticConditionCache, atomic_json,
    make_masks, reflectance, require_digest, sha, stable_seed, unpack,
)
from stf_observation_refinement import box
from summarize_diagnostic_runs import flood_measurements, read_csv

OLD_RUN = WORK / "results/research_2026/sota_refinement_20261126"
RESEARCH_PROTOCOL = ROOT / "docs/SA_STF_UNIFIED_PROTOCOL.md"
CIA_CHECKPOINT = WORK / "checkpoints/external/sa_stf_cia.pth"
CIA_SOURCE = "https://drive.google.com/file/d/1lE4z7dQbo-U2G063MNiM0rTdtVgC9gv9/view"
CIA_PUBLISHED_BYTES = 335_480_076
CIA_MANIFEST = "8af884576a57cc14fa56127156c27e1f7fd2b9a79dcafdc94c3458025cedca4d"
CIA_TARGET = "2002-04-17"
TARGETS = ("2004-12-12", "2005-01-13", "2005-01-29", CIA_TARGET)
NOISES = (0, 1, 2)
MODES = ("original", "coarse_only", "transient_mean", "transient_detail", "transient_displaced")


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cia_data():
    audit = load(AUTHOR_PROTOCOL)
    if audit["CIA_author_test_fine_dates"] != ["2002-04-10", CIA_TARGET, "2002-04-26"]:
        raise ValueError("The CIA fine acquisition dates changed")
    data = Patches("CIA", "test")
    require_digest(data.manifest, CIA_MANIFEST)
    expected_dates = audit["CIA_matching_our_pair_folder_triple"]
    group = audit["CIA_matching_our_group"]
    indices = []
    for i, path in enumerate(data.files):
        row = data.dates[path.stem]
        if row["group"] != group:
            continue
        if [row[k] for k in ("prev_date", "target_date", "next_date")] != expected_dates:
            raise ValueError(f"Unexpected CIA dates for {path}")
        require_digest(path, row["sha256"])
        indices.append(i)
    if len(indices) != 42:
        raise ValueError("Expected all 42 CIA official-date tiles")
    return Subset(data, indices), expected_dates


def cia_inference(root, checkpoint):
    from sa_stf_adapter import build, predict

    data, folder_dates = cia_data()
    if checkpoint.stat().st_size != CIA_PUBLISHED_BYTES:
        raise ValueError("Unexpected CIA checkpoint size")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Build the audited original sampler, then replace all denoiser weights strictly.
    sampler, audit = build("cuda")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    sampler.model_x0.load_state_dict(weights, strict=True)
    del weights
    source = sampler.DDIM.__func__.__globals__
    source["tqdm"] = partial(source["tqdm"], disable=True)
    cache = StaticConditionCache(sampler.model_x0)
    counter = [0]

    def count(_module, _inputs, _output):
        counter[0] += 1

    sampler.model_x0.register_forward_hook(count)

    def native(obs, seed):
        counter[0] = 0
        pred = reflectance(predict(sampler, obs, seed)[0])
        if counter[0] != 50 or pred.shape != (256, 256, 6) or not np.isfinite(pred).all():
            raise ValueError("Invalid CIA prediction or native step count")
        return pred

    folder = root / "native_cia"
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {
        "dataset": "CIA", "target": CIA_TARGET, "folder_dates": folder_dates,
        "fine_dates": load(AUTHOR_PROTOCOL)["CIA_author_test_fine_dates"],
        "source_url": CIA_SOURCE, "checkpoint_sha256": sha(checkpoint),
        "architecture_parameter_values": sum(p.numel() for p in sampler.model_x0.parameters()),
        "manifest_sha256": CIA_MANIFEST, "repeats": list(NOISES), "seed_namespace": SEED_NAMESPACE,
        "steps": 50, "eta": 0.0, "device": "cuda", "precision": "float32", "torch": str(torch.__version__),
        "author_protocol_sha256": sha(AUTHOR_PROTOCOL), "selection_protocol_sha256": sha(RESEARCH_PROTOCOL),
        "unchanged_sampling_methods": audit["sampling_method_AST_unchanged"],
        "runner_sha256": sha(Path(__file__)),
    }
    contract = folder / "protocol.json"
    if contract.exists() and load(contract) != protocol:
        raise ValueError("CIA cache belongs to a different protocol")
    atomic_json(contract, protocol)
    ledger = []
    start = time.monotonic()
    with torch.inference_mode():
        for i, batch in enumerate(DataLoader(data, batch_size=1, num_workers=0), start=1):
            key = batch["key"][0]
            tile = key.rsplit("/", 1)[-1]
            obs, _ = unpack(batch, "cuda")
            cache.clear()
            cache.enabled = True
            initial = None
            if i == 1:
                seed = stable_seed(key, NOISES[0], SEED_NAMESPACE)
                cache.enabled = False
                uncached = native(obs, seed)
                cache.enabled = True
                initial = native(obs, seed)
                if not np.array_equal(uncached, initial):
                    raise ValueError("Cached CIA conditions disagree with native sampling")
            for repeat in NOISES:
                seed = stable_seed(key, repeat, SEED_NAMESPACE)
                path = folder / f"{tile}_{repeat}.npy"
                if not path.is_file():
                    pred = initial if initial is not None and repeat == 0 else native(obs, seed)
                    tmp = path.with_suffix(".tmp")
                    with tmp.open("wb") as stream:
                        np.save(stream, pred, allow_pickle=False)
                    tmp.replace(path)
                ledger.append({"key": key, "repeat": repeat, "seed": seed, "file": path.name, "sha256": sha(path)})
            print(f"CIA {CIA_TARGET} {i}/{len(data)} tiles, {len(ledger)} native draws", flush=True)
    atomic_json(folder / "COMPLETE.json", {
        "protocol_sha256": sha(contract), "predictions": ledger, "cached_first_tile_exact": True,
        "elapsed_seconds": time.monotonic() - start,
    })


def cached_index(folder):
    done = load(folder / "COMPLETE.json")
    contract = folder / "protocol.json"
    require_digest(contract, done["protocol_sha256"])
    index = {}
    for row in done["predictions"]:
        pair = row["key"], row["repeat"]
        path = folder / row["file"]
        if pair in index or row["seed"] != stable_seed(*pair, SEED_NAMESPACE):
            raise ValueError(f"Duplicate or incorrect noise for {pair}")
        require_digest(path, row["sha256"])
        index[pair] = path, row["seed"], None
    return index, load(contract), done["protocol_sha256"]


def paired_input(root, target):
    if target == CIA_TARGET:
        dataset, dates = cia_data()
        index, meta, stamp = cached_index(root / "native_cia")
        if (meta["steps"] != 50 or meta["eta"] != 0.0 or meta["folder_dates"] != dates
                or meta["manifest_sha256"] != CIA_MANIFEST or meta["repeats"] != list(NOISES)
                or meta["selection_protocol_sha256"] != sha(RESEARCH_PROTOCOL)):
            raise ValueError("CIA native inference metadata disagrees with the protocol")
        return dataset, index, [stamp]

    dataset = LGCScene(SCENES[target])
    earlier, prior_stamp = native_predictions(OLD_RUN, target, dataset)
    index, meta, stamp = cached_index(root / "native_lgc" / target)
    if (meta["native_steps"] != 50 or meta["eta"] != 0.0 or meta["sources"] != dataset.source_sha256
            or meta["checkpoint_sha256"] != AUTHOR_HASH or meta["repeats"] != [1, 2]
            or meta["dates"] != list(dataset.dates)):
        raise ValueError("LGC native inference metadata disagrees with the protocol")
    for key, row in earlier.items():
        if (key, 0) in index:
            raise ValueError("The repeated inference must not replace draw zero")
        index[key, 0] = row
    return dataset, index, [prior_stamp, stamp]


def score_tile(batch, target, index, pool):
    key = batch["key"][0]
    before, after = batch["gaps"][0].tolist()
    fraction = before / (before + after)
    truth = reflectance(batch["f1"][0])
    masks = make_masks(batch, truth)
    refiner = refiner_from_batch(batch)
    requests = []
    max_mean_delta = 0.0
    for repeat in NOISES:
        path, seed, earlier_rmse = index[key, repeat]
        if seed != stable_seed(key, repeat, SEED_NAMESPACE):
            raise ValueError(f"Unpaired seed for {key}, draw {repeat}")
        pred = np.load(path, allow_pickle=False)
        if pred.shape != truth.shape or pred.dtype != np.float32 or not np.isfinite(pred).all():
            raise ValueError(f"Wrong archived prediction for {key}")
        outputs = selective_outputs(refiner, pred, fraction)
        outputs["coarse_only"] = pred + refiner.mean_update(pred, calibrated=False)
        cell_mean = box(outputs["transient_mean"])
        for mode in ("transient_detail", "transient_displaced"):
            difference = float(np.max(np.abs(cell_mean - box(outputs[mode]))))
            if difference > 2e-6:
                raise ValueError(f"Matched coarse means differ for {key}/{mode}")
            max_mean_delta = max(max_mean_delta, difference)
        requests.extend((name, repeat, seed, earlier_rmse, outputs[name]) for name in MODES)
    metric = partial(scores, truth=truth, masks=masks, refiner=refiner)
    measured = pool.map(metric, (case[-1] for case in requests))
    rows = []
    for (name, repeat, seed, earlier_rmse, _), values in zip(requests, measured, strict=True):
        if name == "original" and earlier_rmse is not None and abs(values["rmse"] - earlier_rmse) > 1e-9:
            raise ValueError(f"Earlier original prediction disagrees for {key}")
        rows.append({"key": key, "target_date": target, "repeat": repeat, "noise_seed": seed,
                     "model": name, "nfe": 50, **values})
    return rows, max_mean_delta


def score_target(root, target):
    torch.set_num_threads(2)
    dataset, index, source_stamps = paired_input(root, target)
    if len(index) != len(dataset) * len(NOISES):
        raise ValueError("Incorrect native tile count")
    start = time.monotonic()
    rows = []
    loader = DataLoader(dataset, batch_size=1, num_workers=0)
    max_mean_delta = 0.0
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i, batch in enumerate(loader, start=1):
            result, difference = score_tile(batch, target, index, pool)
            rows.extend(result)
            max_mean_delta = max(max_mean_delta, difference)
            if i % 10 == 0 or i == len(dataset):
                print(f"{target} {i}/{len(dataset)} scored tiles ({len(rows)} paired rows)", flush=True)
    folder = root / "paired"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{target}.csv"
    write_csv(path, rows)
    atomic_json(folder / f"{target}_COMPLETE.json", {
        "rows": len(rows), "tiles": len(dataset), "repeats": list(NOISES), "native_protocol_sha256": source_stamps,
        "max_equal_coarse_mean_delta": max_mean_delta, "ledger_sha256": sha(path),
        "protocol_sha256": sha(RESEARCH_PROTOCOL), "script_sha256": sha(Path(__file__)),
        "selection_sha256": sha(ROOT / "scripts/probe_selective_stf_refinement.py"),
        "refiner_sha256": sha(WORK / "tools/stf_observation_refinement.py"),
        "elapsed_seconds": time.monotonic() - start,
    })


def tile_means(rows):
    group = defaultdict(list)
    for r in rows:
        group[r["key"]].append(float(r["rmse"]))
    return {key: fmean(values) for key, values in group.items()}


def spatial_interval(candidate, control):
    blocks = defaultdict(list)
    for key, v in candidate.items():
        row, col = (int(x[1:]) for x in key.rsplit("/", 1)[1].split("_")[-2:])
        blocks[row // 512, col // 512].append(v - control[key])
    sums = np.array([sum(values) for values in blocks.values()])
    counts = np.array([len(values) for values in blocks.values()])
    rng = np.random.default_rng(20261126)
    picks = rng.integers(len(sums), size=(6000, len(sums)))
    diffs = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = (float(x) for x in np.quantile(diffs, [0.025, 0.975]))
    return low, high, len(blocks)


def summarize(root, targets):
    out = []
    for target in targets:
        path = root / "paired" / f"{target}.csv"
        done = load(path.with_name(f"{target}_COMPLETE.json"))
        require_digest(path, done["ledger_sha256"])
        if done["protocol_sha256"] != sha(RESEARCH_PROTOCOL):
            raise ValueError("The frozen analysis protocol changed")
        rows = read_csv(path)
        expected_count = 42 if target == CIA_TARGET else 120
        if len(rows) != done["rows"] or len(rows) != expected_count * len(MODES) * len(NOISES):
            raise ValueError(f"Incomplete ledger for {target}")
        original = [r for r in rows if r["model"] == "original"]
        pairing = {(r["key"], r["repeat"], r["noise_seed"]) for r in original}
        baseline = tile_means(original)
        for mode in MODES:
            items = [r for r in rows if r["model"] == mode]
            if ({(r["key"], r["repeat"], r["noise_seed"]) for r in items} != pairing
                    or len(items) != expected_count * len(NOISES) or len(pairing) != len(items)):
                raise ValueError(f"Unpaired metric records for {target}/{mode}")
            values = flood_measurements(items, [r for r in items if r["repeat"] == "0"], repeats=len(NOISES))
            candidate = tile_means(items)
            lo, hi, clusters = spatial_interval(candidate, baseline)
            deltas = [v - baseline[k] for k, v in candidate.items()]
            out.append({
                "target_date": target, "model": mode, "tiles": len(candidate), "noise_repeats": len(NOISES),
                "mean_rmse": fmean(candidate.values()), "delta_rmse": fmean(deltas),
                "rmse_ci_low": lo, "rmse_ci_high": hi, "spatial_blocks": clusters,
                "tiles_improved": sum(d < 0 for d in deltas),
                "repeat_rmse": json.dumps([fmean(float(r["rmse"]) for r in items if int(r["repeat"]) == n) for n in NOISES]),
                "ssim": values["mean_ssim"], "sam_rad": values["mean_sam_rad"], "ergas": values["mean_ergas"],
                "cc": values["mean_cc"], "boundary_f1": values["local_boundary_f1"] if values["local_cells"] else None,
                "local_cells": values["local_cells"],
                "event_pixels": values["event_pixels"],
                "event_rmse": values["event_rmse"] if values["event_pixels"] else None,
                "event_recall": values["event_recall"] if values["event_pixels"] else None,
                "stable_pixels": values["stable_pixels"],
                "stable_rmse": values["stable_rmse"] if values["stable_pixels"] else None,
                "stable_false_alarm_rate": values["stable_false_alarm_rate"] if values["stable_pixels"] else None,
            })
    write_csv(root / "summary.csv", out)
    atomic_json(root / "SUMMARY.json", {"targets": list(targets), "results": out, "protocol_sha256": sha(RESEARCH_PROTOCOL)})
    for row in out:
        print(f"{row['target_date']} {row['model']} RMSE={row['mean_rmse']:.7f} "
              f"delta={row['delta_rmse']:+.7f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage", choices=("cia", "score", "summary"), required=True)
    p.add_argument("--targets", choices=TARGETS, nargs="+", default=list(TARGETS))
    p.add_argument("--cia-checkpoint", type=Path, default=CIA_CHECKPOINT)
    args = p.parse_args()
    if args.stage == "cia":
        cia_inference(args.out, args.cia_checkpoint)
    elif args.stage == "score":
        for target in args.targets:
            score_target(args.out, target)
    else:
        summarize(args.out, args.targets)


if __name__ == "__main__":
    main()
