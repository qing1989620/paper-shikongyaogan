"""Run the endpoint and event ablations using the frozen SA-STF benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import fmean
import sys
from unittest.mock import patch


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
CONFIG = ROOT / "work/configs/sa_stf_terminal_event_v2.json"


def new_config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def jobs(out):
    arms = new_config()["arms"]
    yield "data", ["verify_data"], out / "DATA_VERIFIED.json"
    for arm in arms:
        yield f"train_{arm}", ["train", "--arm", arm], out / arm / "TRAIN_COMPLETE.json"
        yield f"val_{arm}", ["evaluate", "--split", "val", "--arm", arm], out / arm / "val/EVAL_COMPLETE.json"
    yield "val_split_diffusion", ["evaluate", "--split", "val", "--arm", "split_diffusion"], out / "split_diffusion/val/EVAL_COMPLETE.json"
    for arm in (*arms, "split_diffusion", "published"):
        yield f"test_{arm}", ["evaluate", "--split", "test", "--arm", arm], out / arm / "test/EVAL_COMPLETE.json"
    yield "summarize", ["summarize"], out / "COMPLETE.json"


def read_evaluation(benchmark, folder):
    done = benchmark.read(folder / "EVAL_COMPLETE.json")
    for filename, field in (("per_tile.csv", "ledger_sha256"), ("per_date.csv", "per_date_sha256"),
                            ("protocol.json", "protocol_sha256")):
        benchmark.require_digest(folder / filename, done[field])
    rows = benchmark.read_csv(folder / "per_tile.csv")
    indexed = {(row["key"], row["repeat"]): row for row in rows}
    if len(rows) != len(indexed) or len(rows) != done["rows"]:
        raise ValueError(f"Incomplete evaluation ledger: {folder}")
    return indexed


def summarize(benchmark, out, archive, cfg, thresholds):
    benchmark.require_contract(out, cfg)
    official, scores, operating_points = None, [], []
    frozen_orders = None
    for arm in ("native", "split_diffusion", *cfg["arms"]):
        run = (archive if arm in ("native", "split_diffusion") else out) / arm
        marker = benchmark.read(run / "TRAIN_COMPLETE.json")
        benchmark.require_digest(run / "epochs.csv", marker["history_sha256"])
        history = benchmark.read_csv(run / "epochs.csv")
        schedule = [(row["samples"], row["optimizer_updates"], row["permutation_sha256"]) for row in history]
        if frozen_orders is None:
            frozen_orders = schedule
        if schedule != frozen_orders or len(schedule) != cfg["epochs"]:
            raise ValueError(f"Training order or budget differs for {arm}")

    def totals(rows, field):
        return sum(int(row[field]) for row in rows)

    def measure(rows, threshold):
        events, stable = totals(rows, "event_pixels"), totals(rows, "stable_pixels")
        if threshold is None:
            return 0.0 if events else None, 0.0 if stable else None
        return (totals(rows, f"event_ge_{threshold}") / events if events else None,
                totals(rows, f"stable_ge_{threshold}") / stable if stable else None)

    def choose(rows, budget):
        stable = totals(rows, "stable_pixels")
        if not stable:
            raise ValueError("A matched false-alarm result needs stable evaluation pixels")
        return next((t for t in thresholds if totals(rows, f"stable_ge_{t}") / stable <= budget), None)

    def metric_row(rows, phase, arm, domain, scope):
        per_date = benchmark.score_rows(rows)
        precision_den = totals(rows, "local_pred_boundary")
        recall_den = totals(rows, "local_true_boundary")
        precision = totals(rows, "local_pred_boundary_hit") / precision_den if precision_den else 0
        recall = totals(rows, "local_true_boundary_hit") / recall_den if recall_den else 0
        events, stable = totals(rows, "event_pixels"), totals(rows, "stable_pixels")

        def rmse(key, n):
            return math.sqrt(math.fsum(float(r[key]) for r in rows) / n) if n else None

        return {
            "arm": arm, "split": phase, "dataset": domain, "scope": scope, "rows": len(rows),
            "dates": len({r["date"] for r in rows}),
            "scene_rmse": fmean(item["scene_rmse"] for item in per_date),
            "tile_ssim": fmean(item["mean_tile_ssim"] for item in per_date),
            "event_pixels_over_draws": events,
            "event_rmse": rmse("event_error_pixel_mse_sum", events),
            "event_recall_006": totals(rows, "event_recalled_pixels") / events if events else None,
            "stable_false_alarm_006": totals(rows, "stable_false_alarm_pixels") / stable if stable else None,
            "stable_rmse": rmse("stable_error_pixel_mse_sum", stable),
            "boundary_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        }

    val_thresholds = {}
    for phase in ("val", "test"):
        original = read_evaluation(benchmark, archive / "native" / phase)
        extra = (*cfg["arms"], "split_diffusion", *(("published",) if phase == "test" else ()))
        if phase == "test":
            official = read_evaluation(benchmark, out / "published/test")
            if not official.keys() < original.keys():
                raise ValueError("Published tiles must be a strict subset of the joint evaluation")
        for arm in ("native", *extra):
            source = original if arm == "native" else read_evaluation(benchmark, out / arm / phase)
            if arm != "published" and source.keys() != original.keys():
                raise ValueError(f"Missing matched {phase} rows for {arm}")
            fields = ("noise_seed", "nfe", "spatial_pixels", "date", "event_pixels", "stable_pixels")
            if any(tuple(row[k] for k in fields) != tuple(original[key][k] for k in fields)
                   for key, row in source.items()):
                raise ValueError(f"The evaluation inputs are not matched for {arm}")
            if arm in ("split_diffusion", "published"):
                old = read_evaluation(benchmark, archive / arm / phase)
                if old.keys() != source.keys() or any(
                    not math.isclose(float(row["rmse"]), float(old[key]["rmse"]), rel_tol=0, abs_tol=2e-7)
                    for key, row in source.items()
                ):
                    raise ValueError(f"Replayed predictions differ from the frozen run: {arm}/{phase}")
            for domain in benchmark.DOMAINS:
                scopes = {}
                if arm != "published":
                    scopes["all_dates"] = [r for r in source.values() if r["dataset"] == domain]
                if phase == "test":
                    scopes["author_date"] = [r for key, r in source.items() if key in official and r["dataset"] == domain]
                for scope, rows in scopes.items():
                    scores.append(metric_row(rows, phase, arm, domain, scope))
                    if arm == "native":
                        continue
                    for budget in cfg["stable_false_alarm_limits"]:
                        selected = choose(rows, budget)
                        if phase == "val":
                            val_thresholds[arm, domain, budget] = selected
                        selections = [("diagnostic_threshold", selected)]
                        if phase == "test" and arm != "published":
                            selections.append(("validation_threshold", val_thresholds[arm, domain, budget]))
                        for rule, threshold in selections:
                            recall, rate = measure(rows, threshold)
                            operating_points.append({
                                "arm": arm, "split": phase, "dataset": domain, "scope": scope, "rule": rule,
                                "target_stable_false_alarm": budget, "threshold_reflectance": threshold / 1000
                                if threshold is not None else None, "achieved_stable_false_alarm": rate,
                                "event_recall": recall, "event_pixels_over_draws": totals(rows, "event_pixels"),
                            })
    summary = out / "summary.csv"
    points = out / "recall_at_fpr.csv"
    benchmark.write_csv(summary, scores)
    benchmark.write_csv(points, operating_points)
    benchmark.write_json(out / "COMPLETE.json", {
        "completed_cst": benchmark.now(), "summary_sha256": benchmark.sha(summary),
        "recall_at_fpr_sha256": benchmark.sha(points),
    })


def worker():
    import run_sa_stf_training_benchmark as benchmark
    from sa_stf_terminal_event import (
        THRESHOLDS_MILLI, TRAIN_ARMS, TerminalEventFramework, diagnostic_with_sweep,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify_data", "train", "evaluate", "summarize"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=(*TRAIN_ARMS, "split_diffusion", "published"))
    parser.add_argument("--split", choices=("val", "test"))
    args = parser.parse_args()
    details = new_config()
    if tuple(details["arms"]) != TRAIN_ARMS:
        raise ValueError("Configuration and training arms disagree")
    base = ROOT / details["base_config"]
    cfg = {**benchmark.read(base), **details}
    archive = ROOT / details["archived_run"]
    out = args.out.resolve()
    if out == archive:
        raise ValueError("Use a new output directory for the ablations")
    out.mkdir(parents=True, exist_ok=True)
    original_checkpoint = benchmark.arm_checkpoint

    def checkpoint(run, arm, domain):
        return original_checkpoint(archive if arm == "split_diffusion" else run, arm, domain)

    if args.stage == "verify_data":
        benchmark.require_contract(archive, benchmark.read(base))
        benchmark.require_digest(archive / "summary.csv", benchmark.read(archive / "COMPLETE.json")["summary_sha256"])

    input_files = (*benchmark.FILES, SCRIPT, SCRIPT.with_name("sa_stf_terminal_event.py"),
                   base, archive / "COMPLETE.json", archive / "split_diffusion/TRAIN_COMPLETE.json")
    with patch.multiple(benchmark, CONFIG=CONFIG, FILES=input_files, TrainingFramework=TerminalEventFramework,
                        arm_checkpoint=checkpoint, diagnostic_scores=diagnostic_with_sweep):
        if args.stage == "verify_data":
            benchmark.verify_data(out, cfg)
        elif args.stage == "train" and args.arm in TRAIN_ARMS:
            benchmark.train(out, cfg, args.arm)
        elif args.stage == "evaluate" and args.arm and args.split:
            benchmark.evaluate(out, cfg, args.split, args.arm)
        elif args.stage == "summarize":
            summarize(benchmark, out, archive, cfg, THRESHOLDS_MILLI)
        else:
            parser.error("Specify an arm for training and an arm plus split for evaluation")


if __name__ == "__main__":
    if sys.argv[1:2] == ["queue"]:
        import run_sa_stf_training_queue as supervisor

        with patch.multiple(supervisor, RUNNER=SCRIPT, setup_jobs=jobs), patch.object(sys, "argv", [sys.argv[0], *sys.argv[2:]]):
            supervisor.main()
    else:
        worker()
