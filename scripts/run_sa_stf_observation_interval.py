"""Run the registered SA-STF v4.3 study on the assigned Linux accelerator."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from unittest.mock import patch

from research_runtime import write_json


SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
CONFIG = ROOT / "work/configs/sa_stf_observation_interval_v4_3.json"
DEFAULT_OUT = ROOT / "work/results/research_2026/sa_stf_observation_interval_20261202"
CST = timezone(timedelta(hours=8))
HEALTH_INTERVAL = 2 * 3600
EVAL_MARKERS = ("EVAL_COMPLETE.json", "runtime.json")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def settings():
    cfg = read(CONFIG)
    return {**read(ROOT / cfg["base_config"]), **cfg}


def jobs(cfg):
    yield "data", ["verify_data"], ("DATA_VERIFIED.json",)
    for arm in cfg["arms"]:
        yield f"preflight_{arm}", ["preflight", "--arm", arm], (f"PREFLIGHT_{arm}.json",)
    yield "baseline_preflight", ["baseline_preflight"], ("BASELINE_REPLAY.json",)
    for arm in cfg["arms"]:
        yield f"train_{arm}", ["train", "--arm", arm], tuple(f"{arm}/{n}" for n in ("TRAIN_COMPLETE.json", "train_runtime.json"))
    for split in ("val", "test"):
        for arm in (*cfg["reference_arms"], *cfg["arms"]):
            yield f"{split}_{arm}", ["evaluate", "--arm", arm, "--split", split], tuple(f"{arm}/{split}/{n}" for n in EVAL_MARKERS)
        if split == "val":
            yield "calibrate", ["calibrate"], ("VALIDATION_THRESHOLDS.json",)
            for arm in cfg["modes"]:
                if arm.startswith("intervene_"):
                    yield arm, ["evaluate", "--arm", arm, "--split", "val"], tuple(f"{arm}/val/{n}" for n in EVAL_MARKERS)
    yield "summarize", ["summarize"], ("COMPLETE.json",)


def supervise(out, cfg):
    import fcntl

    schedule = list(jobs(cfg))
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    with (out / "queue.lock").open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"The queue is already running in {out}", flush=True)
            return
        run_schedule(out, schedule)


def run_schedule(out, schedule):
    def completed(markers):
        return all((out / marker).is_file() for marker in markers)

    stage, worker, log_path = None, None, None
    next_health = 0.0

    def status(state, **extra):
        nonlocal next_health
        now = datetime.now(CST)
        monotonic = time.monotonic()
        record = {"state": state, "stage": stage, "supervisor_pid": os.getpid(),
                  "worker_pid": worker.pid if worker is not None else None,
                  "updated_cst": now.isoformat(timespec="seconds"),
                  "completed_stages": [name for name, _, markers in schedule if completed(markers)],
                  "total_stages": len(schedule), "health_interval_seconds": HEALTH_INTERVAL, **extra}
        if log_path is not None:
            record["log"] = log_path.relative_to(out).as_posix()
            record["seconds_since_log_write"] = round(max(0, time.time() - log_path.stat().st_mtime))
        if monotonic >= next_health or state != "running":
            next_health = monotonic + HEALTH_INTERVAL
            record["free_disk_gib"] = round(shutil.disk_usage(out).free / 2**30, 2)
            with (out / "health_checks.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        if state == "running":
            record["next_health_check_cst"] = (now + timedelta(seconds=next_health - monotonic)).isoformat(timespec="seconds")
        write_json(out / "QUEUE_STATUS.json", record)

    def terminate(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        for stage, arguments, markers in schedule:
            if completed(markers):
                continue
            if shutil.disk_usage(out).free < 3 * 2**30:
                raise RuntimeError("Less than 3 GiB available for atomic checkpoints")
            log_path = out / "logs" / f"{stage}.log"
            print(f"{datetime.now(CST).isoformat(timespec='seconds')}  {stage} started", flush=True)
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(f"\n{datetime.now(CST).isoformat(timespec='seconds')} {' '.join(arguments)}\n")
                stream.flush()
                worker = subprocess.Popen([sys.executable, "-B", "-u", str(SCRIPT), *arguments, "--out", str(out)],
                                          cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
                while worker.poll() is None:
                    status("running")
                    try:
                        worker.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        continue
            if worker.returncode != 0 or not completed(markers):
                raise RuntimeError(f"{stage} exited {worker.returncode}; see {log_path}")
            print(f"{datetime.now(CST).isoformat(timespec='seconds')}  {stage} completed", flush=True)
            worker, log_path = None, None
        stage = None
        status("complete")
    except BaseException as error:
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=20)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        status("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def worker(args, cfg):
    import numpy as np
    import scipy
    import torch
    import torchvision

    import run_sa_stf_training_benchmark as benchmark
    import score_sa_stf_observation_interval as scoring
    from check_sa_stf_observation_interval import check_arm, check_baselines
    from run_sa_stf_observed_change import measured
    from run_sa_stf_terminal_event import read_evaluation
    from sa_stf_observation_interval import IntervalFramework
    from sa_stf_observed_change import ObservedChangeFramework
    from sa_stf_supported_boundary import SupportedBoundaryFramework
    from score_sa_stf_observed_change import date_scores

    out = args.out.resolve()
    plan = ROOT / cfg["plan"]
    snapshot = out / "APPROVED_PLAN.md"
    reference_noise = ROOT / "work/configs/sa_stf_laptop_noise_v4_3.json"
    code = set(benchmark.FILES)
    code.update(ROOT / "scripts" / name for name in (
        SCRIPT.name, "check_sa_stf_observation_interval.py", "score_sa_stf_observation_interval.py",
        "sa_stf_observation_interval.py", "sa_stf_observed_change.py", "sa_stf_supported_boundary.py",
        "score_sa_stf_observed_change.py", "score_sa_stf_supported_boundary.py", "check_sa_stf_observed_change.py",
        "run_sa_stf_observed_change.py", "run_sa_stf_terminal_event.py", "research_runtime.py", "sa_stf_portable_initialization.py",
        "probe_sa_stf_v4_1_ablation.py", "sa_stf_terminal_event.py", "train_sa_stf_counterfactual.py",
    ))
    code.update((ROOT / cfg["base_config"], reference_noise))
    refs = {arm: ROOT / path for arm, path in cfg["reference_arms"].items()}
    basemark = [folder.parent / "DATA_VERIFIED.json" for folder in refs.values()]
    base_contract = benchmark.contract
    for reference in basemark:
        code.update(ROOT / name for name in read(reference)["code_sha256"])

    def contract(parameters):
        frozen = base_contract(parameters)
        device = torch.cuda.get_device_properties(0)
        receipts = [*(folder / "TRAIN_COMPLETE.json" for folder in refs.values()), *basemark,
                    refs["native"].parent / "PREFLIGHT_NATIVE.json"]
        return {**frozen, "plan_version": cfg["plan_version"], "plan_sha256": benchmark.sha(snapshot),
                "author_commit": cfg["author_commit"], "scipy": scipy.__version__, "torchvision": torchvision.__version__,
                "device": {"name": device.name, "memory": device.total_memory, "capability": list(torch.cuda.get_device_capability(0)),
                           "torch_cuda_api": torch.version.cuda},
                "reference_receipts": {p.relative_to(ROOT).as_posix(): benchmark.sha(p) for p in receipts},
                "author_initialization": "archived_seeded_cpu_fp32",
                "evaluation_policy": "paired_full_same_accelerator_replay_of_frozen_reference_weights"}

    current = {}

    def factory(arm, device, epochs, seed, *, training, external=None):
        if external is not None:
            raise ValueError("This study uses frozen protocol-trained comparison weights")
        if arm == "native":
            return ObservedChangeFramework(arm, device, epochs, seed, training=training)
        if arm == "within_cell":
            return SupportedBoundaryFramework(arm, device, epochs, seed, training=training)
        model = IntervalFramework(arm, device, epochs, seed, training=training, settings=cfg["interval"], mode=cfg["modes"][arm])
        current["decoder"] = model.observation_decoder if args.command == "evaluate" else None
        return model

    def checkpoint(root, arm, _domain):
        if arm.startswith("intervene_"):
            arm = cfg["intervention_weights"]
        folder = refs.get(arm, root / arm)
        weights = folder / "checkpoint.pth"
        expected = read(folder / "TRAIN_COMPLETE.json")["checkpoint_sha256"]
        benchmark.require_digest(weights, expected)
        return weights, expected

    original_batch = benchmark.batch

    def batch(dataset, index):
        result = original_batch(dataset, index)
        current["obs"] = result[2]
        return result

    def diagnostics(prediction, truth, masks, _saf):
        return scoring.diagnostics(prediction, truth, masks, current["obs"], current.get("decoder"))

    def per_date(rows):
        return date_scores(rows, cfg["stable_false_alarm_limit"])

    with patch.multiple(benchmark, CONFIG=CONFIG, FILES=tuple(sorted(code)), contract=contract,
                        TrainingFramework=factory, batch=batch, arm_checkpoint=checkpoint,
                        diagnostic_scores=diagnostics, score_rows=per_date):
        benchmark.cuda_settings()
        if args.command == "verify_data":
            out.mkdir(parents=True, exist_ok=True)
            if not snapshot.exists():
                snapshot.write_bytes(plan.read_bytes())
            benchmark.require_digest(snapshot, benchmark.sha(plan))
            frozen = contract(cfg)
            for arm, folder in refs.items():
                stamp = read(folder.parent / "DATA_VERIFIED.json")
                if any(stamp[k] != frozen[k] for k in ("manifests_sha256", "vgg_sha256", "author_commit")):
                    raise ValueError(f"Incompatible reference data, VGG or author code: {arm}")
                for name, sha in stamp["code_sha256"].items():
                    benchmark.require_digest(ROOT / name, sha)
                benchmark.require_digest(folder.parent / "APPROVED_PLAN.md", stamp["plan_sha256"])
                for split in ("val", "test"):
                    read_evaluation(benchmark, folder / split)
            scoring.verify_training(out, {**cfg, "arms": []})
            benchmark.verify_data(out, cfg)
            print(f"The {frozen['device']['name']} data and reference checkpoints verified", flush=True)
            return

        frozen = benchmark.require_contract(out, cfg)
        native = refs["native"].parent / "PREFLIGHT_NATIVE.json"
        if args.command == "preflight":
            result = check_arm(out, cfg, args.arm, factory, read(native))
            write_json(out / f"PREFLIGHT_{args.arm}.json", {**result, "contract": frozen})
            print(json.dumps(result, indent=2), flush=True)
            return
        reports = [read(out / f"PREFLIGHT_{arm}.json") for arm in cfg["arms"]]
        if any(record["contract"] != frozen for record in reports):
            raise ValueError("A candidate preflight used a different environment or protocol")
        for key in ("full_initial_weights_sha256", "train_noise_sha256", "timestep", "tile"):
            if reports[0][key] != reports[1][key]:
                raise ValueError(f"The two controlled arms start with different {key}")
        if args.command == "baseline_preflight":
            replay = check_baselines(cfg, factory, read(reference_noise))
            samples = sum(counts["train"] for counts in cfg["expected_counts"].values()) * cfg["epochs"]
            validation = sum(counts["val"] for counts in cfg["expected_counts"].values()) * len(cfg["validation_draws"])
            test = sum(counts["test"] for counts in cfg["expected_counts"].values()) * len(cfg["test_draws"])
            replay_draws = len(refs) * (validation + test)
            new_draws = len(cfg["arms"]) * (validation + test) + (len(cfg["modes"]) - len(cfg["arms"])) * validation
            baseline_seconds = float(np.median([r["seconds"] for r in replay]))
            candidate_seconds = float(np.median([r["ddim_seconds"] for r in reports]))
            speed = {"projected_training_hours": sum(r["warm_step_seconds"] for r in reports) * samples / 3600,
                     "seconds_50_step_baseline_median": baseline_seconds,
                     "seconds_50_step_candidate_median": candidate_seconds,
                     "projected_inference_hours": (replay_draws * baseline_seconds + new_draws * candidate_seconds) / 3600}
            write_json(out / "BASELINE_REPLAY.json", {"contract": frozen, "draws": replay, "timing": speed,
                                                      "future_full_replay_draws": replay_draws})
            print(json.dumps({"replay_draws": replay, "estimate": speed}, indent=2), flush=True)
            return
        if read(out / "BASELINE_REPLAY.json")["contract"] != frozen:
            raise ValueError("The frozen comparisons were not verified on this accelerator")

        if args.command == "train":
            if args.arm not in cfg["arms"]:
                raise ValueError("Only the two approved new arms train")
            folder = out / args.arm
            measured(lambda: benchmark.train(out, cfg, args.arm), folder / "train_runtime.json", (folder / "resume.pth").exists())
        elif args.command == "evaluate":
            if args.split == "test":
                if args.arm.startswith("intervene_"):
                    raise ValueError("Interventions are registered only on validation tiles")
                scoring.require_calibration(out, cfg)
            folder = out / args.arm / args.split
            measured(lambda: benchmark.evaluate(out, cfg, args.split, args.arm), folder / "runtime.json", (folder / "per_tile.csv").exists())
        elif args.command == "calibrate":
            scoring.calibration(out, cfg)
        elif args.command == "summarize":
            scoring.summarize(out, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cfg = settings()
    parser.add_argument("command", choices=("supervise", "verify_data", "preflight", "baseline_preflight", "train",
                                            "evaluate", "calibrate", "summarize"))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--arm", choices=(*cfg["reference_arms"], *cfg["modes"]))
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    if args.command in {"preflight", "train", "evaluate"} and not args.arm:
        parser.error(f"{args.command} requires --arm")
    if args.command == "supervise":
        supervise(args.out.resolve(), cfg)
    else:
        worker(args, cfg)


if __name__ == "__main__":
    main()
