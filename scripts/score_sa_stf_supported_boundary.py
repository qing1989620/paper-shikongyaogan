"""Compare the new decoder arms against the immutable v4.1 evaluation ledgers."""

import math
from unittest.mock import patch

import run_sa_stf_training_benchmark as benchmark
import score_sa_stf_observed_change as scores


def arm_root(out, cfg, arm):
    base = benchmark.ROOT / cfg["reference_run"] if arm in cfg["reference_arms"] else out
    return base / arm


def paired_validation_or_test(out, cfg, phase):
    base_read = scores.read_evaluation

    def reader(b, folder):
        return base_read(b, arm_root(out, cfg, folder.parent.name) / phase)

    groups = [*cfg["reference_arms"], *cfg["arms"]]
    with patch.object(scores, "read_evaluation", reader):
        return scores.paired_evaluations(out, {**cfg, "arms": groups}, phase)


def verify_training(out, cfg):
    previous = benchmark.ROOT / cfg["reference_run"]
    scores.verify_training(previous, {**cfg, "arms": cfg["reference_arms"]})
    scores.verify_training(out, cfg)
    baseline = benchmark.read_csv(previous / "native/epochs.csv")
    paired_order = [row["permutation_sha256"] for row in baseline]
    for arm in cfg["arms"]:
        history = benchmark.read_csv(out / arm / "epochs.csv")
        if [row["permutation_sha256"] for row in history] != paired_order:
            raise ValueError(f"Different training-sample order from the original SA-STF: {arm}")


def calibrate(out, cfg):
    verify_training(out, cfg)
    indexed = paired_validation_or_test(out, cfg, "val")
    limit = cfg["stable_false_alarm_limit"]
    summary = {}
    for arm, ledger in indexed.items():
        selection = {}
        for domain in benchmark.DOMAINS:
            rows = [r for r in ledger.values() if r["dataset"] == domain]
            threshold = scores.select_threshold(rows, limit)
            recall, fpr = scores.operating_point(rows, threshold)
            selection[domain] = {"threshold_milli": threshold, "event_recall": recall, "stable_fpr": fpr}
        path = arm_root(out, cfg, arm)
        summary[arm] = {"by_dataset": selection, "val_ledger_sha256": benchmark.sha(path / "val/per_tile.csv")}
    benchmark.write_json(out / "VALIDATION_THRESHOLDS.json", {"stable_fpr_limit": limit, "arms": summary})


def require_calibration(out, cfg):
    data = benchmark.read(out / "VALIDATION_THRESHOLDS.json")
    if data["stable_fpr_limit"] != cfg["stable_false_alarm_limit"]:
        raise ValueError("Unexpected validation threshold protocol")
    for arm in (*cfg["reference_arms"], *cfg["arms"]):
        folder = arm_root(out, cfg, arm)
        benchmark.require_digest(folder / "val/per_tile.csv", data["arms"][arm]["val_ledger_sha256"])
    return data["arms"]


def edge_metrics(rows):
    measures = {}
    for area in ("cell_edge", "cell_interior"):
        if f"{area}_count" in rows[0]:
            n = scores.count_rows(rows, f"{area}_count")
            value = math.sqrt(scores.total(rows, f"{area}_sse") / n) if n else None
        else:
            value = None
        measures[f"stable_{area}_gradient_rmse"] = value
    return measures


def comparisons(cfg, table, indexed):
    xy = {f'{r["dataset"]}/{r["split"]}/{r["patch_id"]}': (int(r["raw_row"]), int(r["raw_col"]))
          for r in benchmark.read_csv(benchmark.ROOT / cfg["data_manifest"])}
    results = []
    test_scores = {(row["dataset"], row["arm"]): row for row in table if row["split"] == "test"}
    for reference, candidate in (cfg["main_comparison"], *cfg["attribution_comparisons"]):
        for domain in benchmark.DOMAINS:
            a, b = ({key: row for key, row in indexed[arm].items() if row["dataset"] == domain}
                    for arm in (reference, candidate))
            low, high = scores.rmse_interval(a, b, xy, cfg)
            repeats = [
                tuple(scores.dataset_scores([row for row in arm.values() if int(row["repeat"]) == draw],
                                             cfg["stable_false_alarm_limit"]) for arm in (a, b))
                for draw in cfg["test_draws"]
            ]
            for metric, direction in cfg["comparison_directions"].items():
                before = test_scores[domain, reference][metric]
                after = test_scores[domain, candidate][metric]
                delta = after - before if before is not None and after is not None else None
                outcome = ("undefined" if delta is None else "equal" if delta == 0
                           else "improved" if (delta > 0) == (direction == "higher") else "declined")
                noise = [new[metric] - old[metric] for old, new in repeats
                         if new[metric] is not None and old[metric] is not None]
                results.append({
                    "dataset": domain, "reference": reference, "candidate": candidate, "metric": metric,
                    "reference_value": before, "candidate_value": after, "candidate_minus_reference": delta,
                    "direction": direction, "outcome": outcome,
                    "paired_spatial_95ci_low": low if metric == "rmse" else None,
                    "paired_spatial_95ci_high": high if metric == "rmse" else None,
                    "noise_delta_min": min(noise) if noise else None,
                    "noise_delta_max": max(noise) if noise else None,
                })
    return results


def summarize(out, cfg):
    verify_training(out, cfg)
    thresholds = require_calibration(out, cfg)
    summary = []
    for phase in ("val", "test"):
        indexed = paired_validation_or_test(out, cfg, phase)
        for arm, ledger in indexed.items():
            for domain in benchmark.DOMAINS:
                rows = [r for r in ledger.values() if r["dataset"] == domain]
                threshold = thresholds[arm]["by_dataset"][domain]["threshold_milli"]
                recall, fpr = scores.operating_point(rows, threshold)
                summary.append({
                    "split": phase, "arm": arm, "dataset": domain,
                    **scores.dataset_scores(rows, cfg["stable_false_alarm_limit"]), **edge_metrics(rows),
                    "val_threshold_milli": threshold, "recall_at_val_threshold": recall,
                    "stable_fpr_at_val_threshold": fpr,
                })
    differences = comparisons(cfg, summary, indexed)
    primary = [r for r in differences if [r["reference"], r["candidate"]] == cfg["main_comparison"]]
    counter = {key: sum(row["outcome"] == key for row in primary)
               for key in ("improved", "declined", "equal", "undefined")}
    acceptance = ("not_passed" if counter["declined"] else "undetermined" if counter["undefined"]
                  else "passed" if counter["improved"] else "not_passed")

    cases = scores.failure_cases(cfg, {"native": indexed["native"], "observed_change": indexed["cross_cell"]})
    groups = (*cfg["reference_arms"], *cfg["arms"])
    resources = []
    for arm in groups:
        root = arm_root(out, cfg, arm)
        train = benchmark.read(root / "train_runtime.json")
        for phase in ("val", "test"):
            evaluation = benchmark.read(root / phase / "runtime.json")
            resources.append({"arm": arm, "split": phase, "reused_v4_1_record": arm in cfg["reference_arms"],
                              "parameters": benchmark.read(root / "protocol.json")["parameters"],
                              "train_last_worker_seconds": train["seconds"],
                              "train_peak_allocated_mib": train["peak_allocated_mib"],
                              "eval_last_worker_seconds": evaluation["seconds"],
                              "eval_peak_allocated_mib": evaluation["peak_allocated_mib"]})
    tables = {"summary.csv": summary, "comparisons.csv": differences, "resources.csv": resources,
              "failure_cases.csv": cases}
    for name, rows in tables.items():
        if rows:
            benchmark.write_csv(out / name, rows)
    benchmark.write_json(out / "COMPLETE.json", {
        "protocol_id": cfg["protocol_id"], "study": cfg["study"], "seed": cfg["seed"],
        "primary_comparison": cfg["main_comparison"], "acceptance": acceptance,
        "metric_counts": counter, "completed_cst": benchmark.now(),
        "reports_sha256": {name: benchmark.sha(out / name) for name, rows in tables.items() if rows},
    })
    print(f"v4.2 paired development retest: {acceptance} ({counter})", flush=True)
