"""Execute the approved v4.1 comparison from the author's random initialization."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
PLAN = ROOT / "docs/EXPERIMENT_PLAN.md"
CONFIG = ROOT / "work/configs/sa_stf_observed_change_v4_1.json"


def config():
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def jobs(out):
    arms = config()["arms"]
    yield "data", ["verify_data"], out / "DATA_VERIFIED.json"
    yield "preflight_native", ["preflight_native"], out / "PREFLIGHT_NATIVE.json"
    yield "preflight", ["preflight"], out / "PREFLIGHT.json"
    for arm in arms:
        yield f"train_{arm}", ["train", "--arm", arm], out / arm / "TRAIN_COMPLETE.json"
        yield f"val_{arm}", ["evaluate", "--split", "val", "--arm", arm], out / arm / "val/EVAL_COMPLETE.json"
    yield "calibrate", ["calibrate"], out / "VALIDATION_THRESHOLDS.json"
    for arm in arms:
        yield f"test_{arm}", ["evaluate", "--split", "test", "--arm", arm], out / arm / "test/EVAL_COMPLETE.json"
    yield "summarize", ["summarize"], out / "COMPLETE.json"


def supervisor(out):
    import run_sa_stf_training_queue as queue

    argv = [str(SCRIPT), "--out", str(out), "--health-check-hours", "2"]
    with patch.multiple(queue, RUNNER=SCRIPT, CONFIG=CONFIG, setup_jobs=jobs), patch.object(sys, "argv", argv):
        queue.main()


def measured(function, destination, resumed):
    import torch
    from research_runtime import write_json

    started = time.perf_counter()
    function()
    torch.cuda.synchronize()
    write_json(destination, {
        "seconds": time.perf_counter() - started, "resumed": resumed,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    })


def worker(args, cfg):
    import run_sa_stf_training_benchmark as benchmark
    from check_sa_stf_observed_change import check_candidate, check_native
    from sa_stf_observed_change import ARMS, ObservedChangeFramework
    from sa_stf_terminal_event import diagnostic_with_sweep
    from score_sa_stf_observed_change import calibrate, date_scores, summarize

    if tuple(cfg["arms"]) != ARMS:
        raise ValueError("Only the three approved v4.1 groups are available")
    out = args.out.resolve()
    snapshot = out / "APPROVED_PLAN.md"
    paths = (*benchmark.FILES, SCRIPT, *(
        SCRIPT.with_name(filename) for filename in (
            "check_sa_stf_observed_change.py", "sa_stf_observed_change.py", "score_sa_stf_observed_change.py",
            "sa_stf_terminal_event.py", "run_sa_stf_terminal_event.py", "run_sa_stf_training_queue.py",
            "evaluate_sa_stf_refinement.py", "train_sa_stf_counterfactual.py", "research_runtime.py",
        )
    ))
    base_contract = benchmark.contract

    def contract(settings):
        return {**base_contract(settings), "plan_sha256": benchmark.sha(snapshot),
                "plan_version": settings["plan_version"], "author_commit": settings["author_commit"]}

    def score_rows(rows):
        return date_scores(rows, cfg["stable_false_alarm_limit"])

    with patch.multiple(benchmark, CONFIG=CONFIG, FILES=paths, TrainingFramework=ObservedChangeFramework,
                        diagnostic_scores=diagnostic_with_sweep, score_rows=score_rows, contract=contract):
        if args.command == "verify_data":
            source = PLAN.read_bytes()
            if "版本 v4.1" not in source.decode("utf-8") or "已审定" not in source.decode("utf-8"):
                raise ValueError("This run requires the approved v4.1 plan")
            current = subprocess.run(["git", "-C", str(benchmark.AUTHOR), "rev-parse", "HEAD"],
                                     capture_output=True, text=True, check=True).stdout.strip()
            if current != cfg["author_commit"]:
                raise ValueError("The local SA-STF checkout differs from the approved author commit")
            out.mkdir(parents=True, exist_ok=True)
            if not snapshot.exists():
                snapshot.write_bytes(source)
            benchmark.verify_data(out, cfg)
            return
        frozen = benchmark.require_contract(out, cfg)
        if args.command == "preflight_native":
            result = check_native(cfg)
            benchmark.write_json(out / "PREFLIGHT_NATIVE.json", {**result, "contract": frozen})
            return
        if args.command == "preflight":
            reference = benchmark.read(out / "PREFLIGHT_NATIVE.json")
            if reference.pop("contract") != frozen:
                raise ValueError("The native preflight used a different protocol")
            result = check_candidate(out, cfg, reference)
            benchmark.write_json(out / "PREFLIGHT.json", {**result, "contract": frozen})
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
            return
        if benchmark.read(out / "PREFLIGHT.json")["contract"] != frozen:
            raise ValueError("The verified preflight used a different protocol")
        if args.command == "train":
            arm_dir = out / args.arm
            measured(lambda: benchmark.train(out, cfg, args.arm), arm_dir / "train_runtime.json",
                     (arm_dir / "resume.pth").is_file())
        elif args.command == "evaluate":
            if args.split == "test":
                # Threshold selection and all matched validations precede test scoring.
                thresholds = benchmark.read(out / "VALIDATION_THRESHOLDS.json")
                for arm in ARMS:
                    benchmark.require_digest(out / arm / "val/per_tile.csv", thresholds["arms"][arm]["val_ledger_sha256"])
            folder = out / args.arm / args.split
            measured(lambda: benchmark.evaluate(out, cfg, args.split, args.arm), folder / "runtime.json",
                     (folder / "per_tile.csv").is_file())
        elif args.command == "calibrate":
            calibrate(out, cfg)
        elif args.command == "summarize":
            summarize(out, cfg)


def main():
    cfg = config()
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for name in ("queue", "verify_data", "preflight_native", "preflight", "train", "evaluate", "calibrate", "summarize"):
        parser = commands.add_parser(name)
        parser.add_argument("--out", type=Path, required=True)
        if name in ("train", "evaluate"):
            parser.add_argument("--arm", choices=cfg["arms"], required=True)
        if name == "evaluate":
            parser.add_argument("--split", choices=("val", "test"), required=True)
    args = cli.parse_args()
    if args.command == "queue":
        supervisor(args.out.resolve())
    else:
        worker(args, cfg)


if __name__ == "__main__":
    main()
