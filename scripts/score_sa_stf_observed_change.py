"""Apply the v4.1 scorecard to paired full-dataset SA-STF evaluation ledgers."""

from collections import defaultdict
import math
from statistics import fmean

import numpy as np

import run_sa_stf_training_benchmark as benchmark
from run_sa_stf_terminal_event import read_evaluation
from sa_stf_terminal_event import THRESHOLDS_MILLI


FULL_IMAGE_METRICS = ("rmse", "ssim", "cc", "sam_rad", "ergas")
PAIRED_FIELDS = ("dataset", "date", "noise_seed", "nfe", "spatial_pixels", "n_valid_pixels",
                 "event_pixels", "stable_pixels", "local_true_boundary", "local_cells")


def total(rows, field):
    return math.fsum(float(row[field]) for row in rows)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def pooled_rmse(rows, square_error_field, count_field):
    mean_square = ratio(total(rows, square_error_field), total(rows, count_field))
    return math.sqrt(mean_square) if mean_square is not None else None


def count_rows(rows, field):
    return sum(int(row[field]) for row in rows)


def boundary_score(rows):
    truth = count_rows(rows, "local_true_boundary")
    prediction = count_rows(rows, "local_pred_boundary")
    if not truth:
        return None
    if not prediction:
        return 0.0
    recall = count_rows(rows, "local_true_boundary_hit") / truth
    precision = count_rows(rows, "local_pred_boundary_hit") / prediction
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def operating_point(rows, threshold):
    if threshold is None:
        return None, None
    return (
        ratio(count_rows(rows, f"event_ge_{threshold}"), count_rows(rows, "event_pixels")),
        ratio(count_rows(rows, f"stable_ge_{threshold}"), count_rows(rows, "stable_pixels")),
    )


def select_threshold(rows, max_fpr):
    stable = count_rows(rows, "stable_pixels")
    if not stable:
        return None
    # Recall decreases with threshold. The first feasible entry maximizes it.
    return next((t for t in THRESHOLDS_MILLI
                 if count_rows(rows, f"stable_ge_{t}") <= max_fpr * stable), None)


def diagnostics(rows, max_fpr):
    threshold = select_threshold(rows, max_fpr)
    recall, false_alarm = operating_point(rows, threshold)
    return {
        "event_rmse": pooled_rmse(rows, "event_error_pixel_mse_sum", "event_pixels"),
        "boundary_f1": boundary_score(rows),
        "event_recall_at_fpr": recall,
        "stable_rmse": pooled_rmse(rows, "stable_error_pixel_mse_sum", "stable_pixels"),
        "diagnostic_threshold_reflectance": threshold / 1000 if threshold is not None else None,
        "diagnostic_stable_false_alarm_rate": false_alarm,
        "event_pixels": count_rows(rows, "event_pixels"),
        "stable_pixels": count_rows(rows, "stable_pixels"),
        "mixed_change_cells": count_rows(rows, "local_cells"),
    }


def image_scores(rows):
    count = count_rows(rows, "n_valid_pixels")
    rmse = math.sqrt(math.fsum(float(r["rmse"])**2 * int(r["n_valid_pixels"]) for r in rows) / count)
    scores = {"rmse": rmse}
    for metric in FULL_IMAGE_METRICS[1:]:
        # An undefined score stays visible instead of changing the scored tiles by arm.
        values = [float(r[metric]) for r in rows if r[metric] not in ("", None)]
        scores[metric] = fmean(values) if len(values) == len(rows) else None
    return scores


def date_scores(rows, max_fpr):
    slices = defaultdict(list)
    for row in rows:
        slices[row["dataset"], row["date"], int(row["repeat"])].append(row)
    return [
        {"dataset": dataset, "date": date, "repeat": draw, "tiles": len(records),
         "valid_pixels": count_rows(records, "n_valid_pixels"),
         **image_scores(records), **diagnostics(records, max_fpr)}
        for (dataset, date, draw), records in sorted(slices.items())
    ]


def dataset_scores(rows, max_fpr):
    by_date = date_scores(rows, max_fpr)
    scores = {}
    for metric in FULL_IMAGE_METRICS:
        values = [r[metric] for r in by_date]
        scores[metric] = fmean(values) if all(value is not None for value in values) else None
    return {**scores, **diagnostics(rows, max_fpr)}


def verify_training(out, cfg):
    count = sum(sizes["train"] for sizes in cfg["expected_counts"].values())
    epochs = cfg["epochs"]
    updates_per_epoch = math.ceil(count / cfg["effective_batch"])
    reference = None
    for arm in cfg["arms"]:
        path = out / arm
        marker = benchmark.read(path / "TRAIN_COMPLETE.json")
        benchmark.require_digest(path / "epochs.csv", marker["history_sha256"])
        benchmark.require_digest(path / "protocol.json", marker["protocol_sha256"])
        benchmark.require_digest(path / "checkpoint.pth", marker["checkpoint_sha256"])
        if (marker["epochs"], marker["training_samples"], marker["optimizer_updates"]) != (
            epochs, count * epochs, updates_per_epoch * epochs,
        ):
            raise ValueError(f"Incorrect training exposure or update count: {arm}")
        rows = benchmark.read_csv(path / "epochs.csv")
        ledger = [(int(r["epoch"]), int(r["samples"]), int(r["optimizer_updates"])) for r in rows]
        if ledger != [(i, count, i * updates_per_epoch) for i in range(1, epochs + 1)]:
            raise ValueError(f"Incomplete epoch ledger: {arm}")
        signatures = [r["permutation_sha256"] for r in rows]
        if reference is None:
            reference = signatures
        elif signatures != reference:
            raise ValueError(f"The training patches were not paired: {arm}")


def paired_evaluations(out, cfg, phase):
    indexed = {arm: read_evaluation(benchmark, out / arm / phase) for arm in cfg["arms"]}
    baseline = indexed["native"]
    repeat_key = "validation_draws" if phase == "val" else "test_draws"
    keys = {(f"{domain}/{phase}/{dataset.files[index].stem}", str(repeat))
            for domain, dataset, ids in benchmark.select_evaluation(cfg, phase, "native")
            for index in ids for repeat in cfg[repeat_key]}
    for arm, rows in indexed.items():
        if rows.keys() != keys:
            raise ValueError(f"Unexpected or missing paired tile draws: {arm}/{phase}")
        for key, row in rows.items():
            if any(row[field] != baseline[key][field] for field in PAIRED_FIELDS):
                raise ValueError(f"Incomparable evaluated tile: {arm}/{phase}/{key}")
    return indexed


def calibrate(out, cfg):
    verify_training(out, cfg)
    indexed = paired_evaluations(out, cfg, "val")
    max_fpr = cfg["stable_false_alarm_limit"]
    selections = {}
    for arm, records in indexed.items():
        selection = {}
        for domain in benchmark.DOMAINS:
            rows = [r for r in records.values() if r["dataset"] == domain]
            threshold = select_threshold(rows, max_fpr)
            recall, attained = operating_point(rows, threshold)
            selection[domain] = {"threshold_milli": threshold, "event_recall": recall, "stable_fpr": attained}
        selections[arm] = {"by_dataset": selection, "val_ledger_sha256": benchmark.sha(out / arm / "val/per_tile.csv")}
    benchmark.write_json(out / "VALIDATION_THRESHOLDS.json", {"stable_fpr_limit": max_fpr, "arms": selections})


def rmse_interval(reference, candidate, coordinates, cfg):
    """Resample 512-pixel spatial blocks within dates, holding paired noise draws together."""
    settings = cfg["bootstrap"]
    width = settings["spatial_block_size"]
    repeats = {repeat: i for i, repeat in enumerate(cfg["test_draws"])}
    dates = defaultdict(dict)
    for index, b in reference.items():
        a = candidate[index]
        row, col = coordinates[b["key"]]
        block = dates[b["date"]].setdefault((row // width, col // width), np.zeros((len(repeats), 3)))
        n = int(b["n_valid_pixels"])
        block[repeats[int(b["repeat"])]] += (float(b["rmse"])**2 * n, float(a["rmse"])**2 * n, n)
    rng = np.random.default_rng(settings["seed"])
    changes = []
    for blocks in dates.values():
        values = np.stack(list(blocks.values()))
        indices = rng.integers(0, len(values), (settings["replicates"], len(values)))
        sums = values[indices].sum(axis=1)
        mse = sums[:, :, :2] / sums[:, :, 2, None]
        roots = np.sqrt(mse)
        changes.append((roots[:, :, 1] - roots[:, :, 0]).mean(axis=1))
    return np.quantile(np.mean(changes, axis=0), (0.025, 0.975)).tolist()


def score_differences(out, cfg, table, evaluations):
    manifest = benchmark.read_csv(benchmark.ROOT / cfg["data_manifest"])
    xy = {f'{r["dataset"]}/{r["split"]}/{r["patch_id"]}': (int(r["raw_row"]), int(r["raw_col"]))
          for r in manifest}
    by_group = {(r["dataset"], r["arm"]): r for r in table if r["split"] == "test"}
    differences = []
    for reference, candidate in (("native", "observed_change"), ("native", "native_event"),
                                 ("native_event", "observed_change")):
        for domain in benchmark.DOMAINS:
            left, right = ({key: r for key, r in evaluations[arm].items() if r["dataset"] == domain}
                           for arm in (reference, candidate))
            low, high = rmse_interval(left, right, xy, cfg)
            repeat_pairs = [
                [dataset_scores([r for r in group.values() if int(r["repeat"]) == repeat],
                                cfg["stable_false_alarm_limit"]) for group in (left, right)]
                for repeat in cfg["test_draws"]
            ]
            for metric, direction in cfg["comparison_directions"].items():
                prior = by_group[domain, reference][metric]
                new = by_group[domain, candidate][metric]
                delta = new - prior if prior is not None and new is not None else None
                gain = None if delta is None else delta if direction == "higher" else -delta
                outcome = ("undefined" if gain is None else "improved" if gain > 0
                           else "declined" if gain < 0 else "equal")
                noise_deltas = [b[metric] - a[metric] for a, b in repeat_pairs
                                if a[metric] is not None and b[metric] is not None]
                differences.append({
                    "dataset": domain, "reference": reference, "candidate": candidate, "metric": metric,
                    "reference_value": prior, "candidate_value": new, "candidate_minus_reference": delta,
                    "direction": direction, "outcome": outcome,
                    "paired_spatial_95ci_low": low if metric == "rmse" else None,
                    "paired_spatial_95ci_high": high if metric == "rmse" else None,
                    "noise_delta_min": min(noise_deltas) if noise_deltas else None,
                    "noise_delta_max": max(noise_deltas) if noise_deltas else None,
                })
    return differences


def failure_cases(cfg, indexed):
    cases = []
    for domain in benchmark.DOMAINS:
        tiles = defaultdict(list)
        for index, row in indexed["observed_change"].items():
            if row["dataset"] == domain:
                tiles[row["key"]].append((indexed["native"][index], row))
        for subject, fields in (
            ("short_event", ("event_error_pixel_mse_sum", "event_pixels")),
            ("stable_area", ("stable_error_pixel_mse_sum", "stable_pixels")),
        ):
            ranked = []
            for key, pairs in tiles.items():
                left, right = zip(*pairs)
                a, b = (pooled_rmse(records, *fields) for records in (left, right))
                if a is not None and b is not None:
                    ranked.append({"dataset": domain, "case_type": subject, "key": key, "date": left[0]["date"],
                                   "native_rmse": a, "candidate_rmse": b, "candidate_minus_native": b - a,
                                   "pixels_per_draw": int(left[0][fields[1]]), "draws": len(cfg["test_draws"])})
            cases.extend(sorted(ranked, key=lambda r: -r["candidate_minus_native"])[:3])
    return cases


def summarize(out, cfg):
    verify_training(out, cfg)
    threshold_path = out / "VALIDATION_THRESHOLDS.json"
    thresholds = benchmark.read(threshold_path)
    summary = []
    for phase in ("val", "test"):
        indexed = paired_evaluations(out, cfg, phase)
        for arm, rows in indexed.items():
            benchmark.require_digest(out / arm / "val/per_tile.csv", thresholds["arms"][arm]["val_ledger_sha256"])
            for domain in benchmark.DOMAINS:
                records = [r for r in rows.values() if r["dataset"] == domain]
                frozen = thresholds["arms"][arm]["by_dataset"][domain]["threshold_milli"]
                recall, false_alarm = operating_point(records, frozen)
                summary.append({
                    "split": phase, "arm": arm, "dataset": domain,
                    **dataset_scores(records, cfg["stable_false_alarm_limit"]),
                    "val_threshold_milli": frozen, "recall_at_val_threshold": recall,
                    "stable_fpr_at_val_threshold": false_alarm,
                })
    comparisons = score_differences(out, cfg, summary, indexed)
    main = [r for r in comparisons if (r["reference"], r["candidate"]) == ("native", "observed_change")]
    counts = {name: sum(r["outcome"] == name for r in main) for name in ("improved", "declined", "equal", "undefined")}
    verdict = ("not_passed" if counts["declined"] else "undetermined" if counts["undefined"]
               else "passed" if counts["improved"] else "not_passed")
    resources = []
    for arm in cfg["arms"]:
        path = out / arm
        train = benchmark.read(path / "train_runtime.json")
        for phase in ("val", "test"):
            score = benchmark.read(path / phase / "runtime.json")
            resources.append({"arm": arm, "split": phase,
                              "parameters": benchmark.read(path / "protocol.json")["parameters"],
                              "train_last_worker_seconds": train["seconds"],
                              "train_last_worker_resumed": train["resumed"],
                              "train_peak_allocated_mib": train["peak_allocated_mib"],
                              "eval_last_worker_seconds": score["seconds"],
                              "eval_last_worker_resumed": score["resumed"],
                              "eval_peak_allocated_mib": score["peak_allocated_mib"]})
    reports = {"summary.csv": summary, "comparisons.csv": comparisons,
               "resources.csv": resources, "failure_cases.csv": failure_cases(cfg, indexed)}
    for name, rows in reports.items():
        if rows:
            benchmark.write_csv(out / name, rows)
    benchmark.write_json(out / "COMPLETE.json", {
        "protocol_id": cfg["protocol_id"], "seed": cfg["seed"], "completed_cst": benchmark.now(),
        "primary_comparison": ["native", "observed_change"], "acceptance": verdict,
        "metric_counts": counts, "validation_thresholds_sha256": benchmark.sha(threshold_path),
        "reports_sha256": {name: benchmark.sha(out / name) for name, rows in reports.items() if rows},
    })
    print(f"v4.1 primary comparison: {verdict} ({counts})", flush=True)
