"""Run the two v4.2 decoder arms and the frozen validation interventions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
CONFIG = ROOT / "work/configs/sa_stf_supported_boundary_v4_2.json"
PLAN = ROOT / "docs/SA_STF_SUPPORTED_BOUNDARY_PROTOCOL_20261201.md"


def read_config():
    declared = json.loads(CONFIG.read_text(encoding="utf-8"))
    original = json.loads((ROOT / declared["base_config"]).read_text(encoding="utf-8"))
    return {**original, **declared, "reference_arms": original["arms"]}


def jobs(out):
    arms = read_config()["arms"]
    yield "data", ["verify_data"], out / "DATA_VERIFIED.json"
    for arm in arms:
        yield f"preflight_{arm}", ["preflight", "--arm", arm], out / f"PREFLIGHT_{arm}.json"
    for arm in arms:
        yield f"train_{arm}", ["train", "--arm", arm], out / arm / "TRAIN_COMPLETE.json"
        yield f"val_{arm}", ["evaluate", "--split", "val", "--arm", arm], out / arm / "val/EVAL_COMPLETE.json"
    yield "calibrate", ["calibrate"], out / "VALIDATION_THRESHOLDS.json"
    yield "intervene_v4_1", ["intervene"], out / "v4_1_validation_ablation/COMPLETE.json"
    for arm in arms:
        yield f"test_{arm}", ["evaluate", "--split", "test", "--arm", arm], out / arm / "test/EVAL_COMPLETE.json"
    yield "summarize", ["summarize"], out / "COMPLETE.json"


def supervise(out):
    import run_sa_stf_training_queue as queue

    argv = [str(SCRIPT), "--out", str(out), "--health-check-hours", "2"]
    with patch.multiple(queue, RUNNER=SCRIPT, CONFIG=CONFIG, setup_jobs=jobs), patch.object(sys, "argv", argv):
        queue.main()


def verify_references(benchmark, cfg, reference, old):
    benchmark.require_digest(ROOT / cfg["base_config"], old["config_sha256"])
    receipt = benchmark.read(ROOT / cfg["archive_receipt"])
    if not receipt["verified"] or receipt["source"] != cfg["reference_run"]:
        raise ValueError("The completed v4.1 study has not been archived")
    for name, expected in old["code_sha256"].items():
        benchmark.require_digest(ROOT / name, expected)
    current = subprocess.run(
        ["git", "-C", str(benchmark.AUTHOR), "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
    ).stdout.strip()
    if current != cfg["author_commit"]:
        raise ValueError("The author commit differs from the frozen comparison")
    pilot = ROOT / cfg["pilot"]
    done = benchmark.read(pilot / "COMPLETE.json")
    if done["scope"] != "pilot" or done["draws"] != 16:
        raise ValueError("The registered sixteen-draw pilot is incomplete")
    benchmark.require_digest(pilot / "summary.csv", done["summary_sha256"])
    benchmark.require_digest(pilot / "per_tile.csv", done["ledger_sha256"])
    benchmark.require_digest(reference / "APPROVED_PLAN.md", old["plan_sha256"])


def worker(args, cfg):
    import run_sa_stf_training_benchmark as benchmark
    from check_sa_stf_supported_boundary import run_preflight
    from probe_sa_stf_v4_1_ablation import run as intervene
    from probe_sa_stf_v4_1_ablation import stable_edge_errors
    from run_sa_stf_observed_change import measured
    from sa_stf_supported_boundary import ARMS, SupportedBoundaryFramework
    from sa_stf_terminal_event import diagnostic_with_sweep
    from score_sa_stf_observed_change import date_scores
    from score_sa_stf_supported_boundary import calibrate, require_calibration, summarize

    if tuple(cfg["arms"]) != ARMS:
        raise ValueError("The scheduled arms differ from the registered graph conditions")
    out = args.out.resolve()
    previous = ROOT / cfg["reference_run"]
    old = benchmark.read(previous / "DATA_VERIFIED.json")
    snapshot = out / "APPROVED_PLAN.md"
    reference_preflight = previous / "PREFLIGHT_NATIVE.json"
    code = set(benchmark.FILES) | {ROOT / name for name in old["code_sha256"]}
    code.update({SCRIPT, ROOT / cfg["base_config"], *(
        SCRIPT.with_name(filename) for filename in (
            "sa_stf_supported_boundary.py", "check_sa_stf_supported_boundary.py",
            "probe_sa_stf_v4_1_ablation.py", "score_sa_stf_supported_boundary.py",
        )
    )})
    references = [
        previous / "COMPLETE.json", previous / "DATA_VERIFIED.json", reference_preflight,
        ROOT / cfg["archive_receipt"], ROOT / cfg["pilot"] / "COMPLETE.json",
        *(previous / arm / filename for arm in cfg["reference_arms"]
          for filename in ("TRAIN_COMPLETE.json", "val/EVAL_COMPLETE.json", "test/EVAL_COMPLETE.json")),
    ]
    base_contract = benchmark.contract

    def contract(settings):
        frozen = base_contract(settings)
        if any(frozen[k] != old[k] for k in ("manifests_sha256", "vgg_sha256", "torch", "numpy")):
            raise ValueError("The shared data, VGG features, or numerical environment changed")
        return {**frozen, "plan_version": cfg["plan_version"], "plan_sha256": benchmark.sha(snapshot),
                "author_commit": cfg["author_commit"],
                "reference_sha256": {p.relative_to(ROOT).as_posix(): benchmark.sha(p) for p in references}}

    def metrics(pred, truth, masks, saf):
        return {**diagnostic_with_sweep(pred, truth, masks, saf), **stable_edge_errors(pred, truth, masks[4])}

    def per_date(rows):
        return date_scores(rows, cfg["stable_false_alarm_limit"])

    with patch.multiple(benchmark, CONFIG=CONFIG, FILES=tuple(sorted(code)), TrainingFramework=SupportedBoundaryFramework,
                        diagnostic_scores=metrics, score_rows=per_date, contract=contract):
        if args.command == "verify_data":
            verify_references(benchmark, cfg, previous, old)
            out.mkdir(parents=True, exist_ok=True)
            if not snapshot.exists():
                snapshot.write_bytes(PLAN.read_bytes())
            benchmark.verify_data(out, cfg)
            return
        frozen = benchmark.require_contract(out, cfg)
        if args.command == "preflight":
            paired = None
            if args.arm != ARMS[0]:
                paired = benchmark.read(out / f"PREFLIGHT_{ARMS[0]}.json")
                if paired["contract"] != frozen:
                    raise ValueError("The first preflight used a different protocol")
            result = run_preflight(out, cfg, args.arm, benchmark.read(reference_preflight), paired)
            benchmark.write_json(out / f"PREFLIGHT_{args.arm}.json", {**result, "contract": frozen})
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
            return
        for arm in ARMS:
            if benchmark.read(out / f"PREFLIGHT_{arm}.json")["contract"] != frozen:
                raise ValueError(f"The {arm} preflight used a different protocol")
        if args.command == "train":
            folder = out / args.arm
            measured(lambda: benchmark.train(out, cfg, args.arm), folder / "train_runtime.json",
                     (folder / "resume.pth").is_file())
        elif args.command == "evaluate":
            if args.split == "test":
                require_calibration(out, cfg)
            folder = out / args.arm / args.split
            measured(lambda: benchmark.evaluate(out, cfg, args.split, args.arm), folder / "runtime.json",
                     (folder / "per_tile.csv").is_file())
        elif args.command == "calibrate":
            calibrate(out, cfg)
        elif args.command == "intervene":
            intervene(out / "v4_1_validation_ablation", "full")
        elif args.command == "summarize":
            summarize(out, cfg)


def main():
    cfg = read_config()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("queue", "verify_data", "preflight", "train", "evaluate", "calibrate", "intervene", "summarize"):
        item = commands.add_parser(name)
        item.add_argument("--out", type=Path, required=True)
        if name in ("preflight", "train", "evaluate"):
            item.add_argument("--arm", choices=cfg["arms"], required=True)
        if name == "evaluate":
            item.add_argument("--split", choices=("val", "test"), required=True)
    args = parser.parse_args()
    if args.command == "queue":
        supervise(args.out.resolve())
    else:
        worker(args, cfg)


if __name__ == "__main__":
    main()
