"""Score four same-host paired arms and two validation-only interval interventions."""

from collections import defaultdict
import hashlib
import math

import numpy as np

import run_sa_stf_training_benchmark as benchmark
import score_sa_stf_observed_change as scores
from probe_sa_stf_v4_1_ablation import stable_edge_errors
from run_flood_diagnostics import cell_reduce
from sa_stf_terminal_event import diagnostic_with_sweep
from score_sa_stf_supported_boundary import comparisons, edge_metrics


def diagnostics(prediction, truth, masks, obs, decoder):
    result = {**diagnostic_with_sweep(prediction, truth, masks, None), **stable_edge_errors(prediction, truth, masks[4])}
    target = cell_reduce(truth, "mean")
    coarse = cell_reduce(prediction, "mean")
    raw = cell_reduce(benchmark.reflectance(obs["c1"][0]), "mean")
    result.update(coarse_values=target.size, output_coarse_sse=float(np.square(coarse - target).sum(dtype=np.float64)),
                  raw_coarse_sse=float(np.square(raw - target).sum(dtype=np.float64)))
    if decoder is not None:
        center, scale = decoder.interval(obs)
        center = center[0].permute(1, 2, 0).cpu().numpy()
        width = decoder.half_width(scale)[0].permute(1, 2, 0).cpu().numpy()
        error = np.abs(center - target)
        result.update(interval_values=target.size, covered_values=int(np.count_nonzero(error <= width)),
                      output_in_interval=int(np.count_nonzero(np.abs(coarse - center) <= width)),
                      half_width_sum=float(width.sum(dtype=np.float64)),
                      center_absolute_error_sum=float(error.sum(dtype=np.float64)),
                      center_sse=float(np.square(error).sum(dtype=np.float64)))
    return result


def observation_scores(rows):
    count = scores.count_rows(rows, "coarse_values")
    result = {
        "output_coarse_rmse": math.sqrt(scores.total(rows, "output_coarse_sse") / count),
        "raw_modis_rmse": math.sqrt(scores.total(rows, "raw_coarse_sse") / count),
    }
    if "interval_values" in rows[0]:
        count = scores.count_rows(rows, "interval_values")
        result.update(interval_coverage=scores.count_rows(rows, "covered_values") / count,
                      output_inside_interval=scores.count_rows(rows, "output_in_interval") / count,
                      mean_half_width=scores.total(rows, "half_width_sum") / count,
                      center_mae=scores.total(rows, "center_absolute_error_sum") / count,
                      center_rmse=math.sqrt(scores.total(rows, "center_sse") / count))
    return result


def verify_training(out, cfg):
    groups = {arm: benchmark.ROOT / path for arm, path in cfg["reference_arms"].items()}
    groups.update({arm: out / arm for arm in cfg["arms"]})
    count = sum(c["train"] for c in cfg["expected_counts"].values())
    order = [benchmark.epoch_schedule(cfg["seed"], e, count) for e in range(cfg["epochs"])]
    expected = [hashlib.sha256(np.array(permutation, dtype="<i4").tobytes()).hexdigest()
                for permutation in order]
    for arm, folder in groups.items():
        scores.verify_training(folder.parent, {**cfg, "arms": [arm]})
        rows = benchmark.read_csv(folder / "epochs.csv")
        if [r["permutation_sha256"] for r in rows] != expected:
            raise ValueError(f"Different training permutation from the frozen protocol: {arm}")
        if benchmark.read(folder / "protocol.json")["seed"] != cfg["seed"]:
            raise ValueError(f"Wrong checkpoint seed: {arm}")


def calibration(out, cfg):
    verify_training(out, cfg)
    groups = [*cfg["reference_arms"], *cfg["arms"]]
    indexed = scores.paired_evaluations(out, {**cfg, "arms": groups}, "val")
    limit = cfg["stable_false_alarm_limit"]
    selection = {}
    for arm, ledger in indexed.items():
        by_dataset = {}
        for domain in benchmark.DOMAINS:
            rows = [r for r in ledger.values() if r["dataset"] == domain]
            threshold = scores.select_threshold(rows, limit)
            recall, fpr = scores.operating_point(rows, threshold)
            by_dataset[domain] = {"threshold_milli": threshold, "event_recall": recall, "stable_fpr": fpr}
        selection[arm] = {"by_dataset": by_dataset, "val_ledger_sha256": benchmark.sha(out / arm / "val/per_tile.csv")}
    benchmark.write_json(out / "VALIDATION_THRESHOLDS.json", {"stable_fpr_limit": limit, "arms": selection})


def require_calibration(out, cfg):
    receipt = benchmark.read(out / "VALIDATION_THRESHOLDS.json")
    if receipt["stable_fpr_limit"] != cfg["stable_false_alarm_limit"]:
        raise ValueError("Calibration uses the wrong stable false alarm limit")
    for arm in (*cfg["reference_arms"], *cfg["arms"]):
        benchmark.require_digest(out / arm / "val/per_tile.csv", receipt["arms"][arm]["val_ledger_sha256"])
    return receipt["arms"]


def summarize(out, cfg):
    verify_training(out, cfg)
    groups = [*cfg["reference_arms"], *cfg["arms"]]
    thresholds = require_calibration(out, cfg)
    limit = cfg["stable_false_alarm_limit"]
    summary, dates = [], []
    for phase in ("val", "test"):
        indexed = scores.paired_evaluations(out, {**cfg, "arms": groups}, phase)
        for arm, ledger in indexed.items():
            by_date = defaultdict(list)
            for row in ledger.values():
                by_date[row["dataset"], row["date"]].append(row)
            for (domain, date), rows in sorted(by_date.items()):
                dates.append({"split": phase, "arm": arm, "dataset": domain, "date": date,
                              **observation_scores(rows), **scores.dataset_scores(rows, limit)})
            for domain in benchmark.DOMAINS:
                rows = [r for r in ledger.values() if r["dataset"] == domain]
                threshold = thresholds[arm]["by_dataset"][domain]["threshold_milli"]
                recall, fpr = scores.operating_point(rows, threshold)
                summary.append({"split": phase, "arm": arm, "dataset": domain,
                                **scores.dataset_scores(rows, limit), **edge_metrics(rows),
                                **observation_scores(rows), "val_threshold_milli": threshold,
                                "recall_at_val_threshold": recall, "stable_fpr_at_val_threshold": fpr})
    differences = comparisons(cfg, summary, indexed)
    primary = [r for r in differences if [r["reference"], r["candidate"]] == cfg["main_comparison"]]
    metric_counts = {name: sum(r["outcome"] == name for r in primary)
                     for name in ("improved", "declined", "equal", "undefined")}
    if len(primary) != len(benchmark.DOMAINS) * len(cfg["comparison_directions"]):
        raise ValueError("The primary comparison does not contain the full scorecard")
    interventions = [cfg["intervention_weights"], *[a for a in cfg["modes"] if a.startswith("intervene_")]]
    validation = scores.paired_evaluations(out, {**cfg, "arms": ["native", *interventions]}, "val")
    intervention_table = []
    for arm in interventions:
        for domain in benchmark.DOMAINS:
            rows = [r for r in validation[arm].values() if r["dataset"] == domain]
            intervention_table.append({"arm": arm, "dataset": domain, **scores.dataset_scores(rows, limit),
                                       **observation_scores(rows)})
    case_table = scores.failure_cases(cfg, {"native": indexed["native"], "observed_change": indexed["cell_interval"]})
    resources = []
    for arm in groups:
        source = benchmark.ROOT / cfg["reference_arms"][arm] if arm in cfg["reference_arms"] else out / arm
        training = benchmark.read(source / "TRAIN_COMPLETE.json")
        runtime = benchmark.read(source / "train_runtime.json")
        for phase in ("val", "test"):
            inference = benchmark.read(out / arm / phase / "runtime.json")
            resources.append({"arm": arm, "split": phase, "reused_training": arm in cfg["reference_arms"],
                              "training_samples": training["training_samples"], "optimizer_updates": training["optimizer_updates"],
                              "train_last_worker_seconds": runtime["seconds"], "train_peak_mib": runtime["peak_allocated_mib"],
                              "eval_seconds": inference["seconds"], "eval_peak_mib": inference["peak_allocated_mib"]})
    tables = {"summary.csv": summary, "comparisons.csv": differences, "observation_by_date.csv": dates,
              "interventions.csv": intervention_table, "failure_cases.csv": case_table, "resources.csv": resources}
    hashes = {}
    for file, rows in tables.items():
        if rows:
            # Some measurement fields exist only for the interval models.
            fields = dict.fromkeys(key for row in rows for key in row)
            benchmark.write_csv(out / file, [{key: row.get(key) for key in fields} for row in rows])
            hashes[file] = benchmark.sha(out / file)
    passed = metric_counts["improved"] > metric_counts["declined"]
    benchmark.write_json(out / "COMPLETE.json", {
        "protocol_id": cfg["protocol_id"], "study": cfg["study"], "seed": cfg["seed"],
        "primary_comparison": cfg["main_comparison"], "metric_counts": metric_counts,
        "acceptance": "passed" if passed else "not_passed", "baseline_evaluation": "replayed_on_same_host",
        "completed_cst": benchmark.now(), "reports_sha256": hashes,
    })
    print(f"v4.3 paired development retest {'passed' if passed else 'did not pass'}: {metric_counts}", flush=True)
