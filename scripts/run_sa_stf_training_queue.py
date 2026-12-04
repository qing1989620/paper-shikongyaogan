"""Run the frozen whole-dataset benchmark serially and leave restartable journals."""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timedelta, timezone
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from research_runtime import write_json


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_sa_stf_training_benchmark.py"
CONFIG = ROOT / "work/configs/sa_stf_full_training_v1.json"
CHINA = timezone(timedelta(hours=8))
NO_WINDOW = subprocess.CREATE_NO_WINDOW
WINDOWS_FAST_FAIL = 0xC0000409


def setup_jobs(out):
    declared = json.loads(CONFIG.read_text(encoding="utf-8"))["arms"]
    arms = ["native", "full", *(a for a in declared if a not in {"native", "full"})]
    yield "data", ["verify_data"], out / "DATA_VERIFIED.json"
    for arm in arms:
        yield f"train_{arm}", ["train", "--arm", arm], out / arm / "TRAIN_COMPLETE.json"
        yield f"val_{arm}", ["evaluate", "--split", "val", "--arm", arm], out / arm / "val/EVAL_COMPLETE.json"
    for arm in (*arms, "published"):
        yield f"test_{arm}", ["evaluate", "--split", "test", "--arm", arm], out / arm / "test/EVAL_COMPLETE.json"
    yield "summarize", ["summarize"], out / "COMPLETE.json"


def gpu_status():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True, creationflags=NO_WINDOW,
        )
        usage, used, total, temperature = (int(x) for x in result.stdout.strip().split(","))
        return {"utilization_pct": usage, "used_mib": used, "total_mib": total, "temperature_c": temperature}
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"error": str(error)}


def queue(out, lock, health_interval):
    lock.seek(0)
    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    status_path = out / "QUEUE_STATUS.json"
    logs = out / "logs"
    logs.mkdir(exist_ok=True)
    health = out / ("health_hourly.jsonl" if health_interval == 3600 else "health_checks.jsonl")
    next_health = 0
    jobs = list(setup_jobs(out))
    clock = ctypes.windll.kernel32.SetThreadExecutionState
    awake = bool(clock(0x80000000 | 0x00000001))
    job = None
    stage = None
    worker_log = None
    started = time.monotonic()

    def poll(state, **extra):
        nonlocal next_health
        local = datetime.now(CHINA)
        monotonic = time.monotonic()
        check_now = monotonic >= next_health or state != "running"
        if check_now:
            next_health = monotonic + health_interval
        snapshot = {
            "state": state, "stage": stage, "worker_pid": job.pid if job is not None else None,
            "supervisor_pid": os.getpid(),
            "updated_cst": local.isoformat(timespec="seconds"), "awake_requested": awake,
            "health_interval_seconds": health_interval,
            "next_health_check_cst": (
                (local + timedelta(seconds=max(0, next_health - monotonic))).isoformat(timespec="seconds")
                if state in {"running", "retrying"} else None
            ),
            "completed_stages": [label for label, _, marker in jobs if marker.is_file()],
            "total_stages": len(jobs), "queue_uptime_seconds": round(monotonic - started),
            "free_disk_gib": round(shutil.disk_usage(out).free / 2**30, 2), **extra,
        }
        if worker_log is not None:
            snapshot["log"] = worker_log.relative_to(out).as_posix()
            snapshot["seconds_since_log_write"] = round(max(0, time.time() - worker_log.stat().st_mtime))
        if check_now:
            snapshot["gpu"] = gpu_status()
            with health.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(snapshot, ensure_ascii=False) + "\n")
        write_json(status_path, snapshot)

    try:
        for stage, arguments, marker in jobs:
            if marker.is_file():
                continue
            if shutil.disk_usage(out).free < 3 * 2**30:
                raise RuntimeError("At least 3 GiB of free space is required for atomic resume checkpoints")
            worker_log = logs / f"{stage}.log"
            for attempt in range(1, 4):
                with worker_log.open("a", encoding="utf-8") as stream:
                    stream.write(f"\n{datetime.now(CHINA).isoformat()} attempt={attempt} {' '.join(arguments)}\n")
                    stream.flush()
                    job = subprocess.Popen(
                        [sys.executable, "-B", "-X", "utf8", "-u", str(RUNNER), *arguments, "--out", str(out)],
                        cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, creationflags=NO_WINDOW,
                    )
                    while job.poll() is None:
                        poll("running", attempt=attempt)
                        time.sleep(20)
                if not job.returncode and marker.is_file():
                    break
                if (job.returncode & 0xFFFFFFFF) != WINDOWS_FAST_FAIL or attempt == 3:
                    raise RuntimeError(f"{stage} exit={job.returncode}, see {worker_log.name}")
                poll("retrying", attempt=attempt, error=f"Windows worker exit 0x{WINDOWS_FAST_FAIL:08X}")
                time.sleep(20)
            job, worker_log = None, None
        stage = None
        poll("complete")
    except BaseException as error:
        if job is not None and job.poll() is None:
            job.terminate()
            job.wait(timeout=15)
        poll("interrupted" if isinstance(error, KeyboardInterrupt) else "failed", error=str(error))
        raise
    finally:
        clock(0x80000000)
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--health-check-hours", type=int, default=1, choices=(1, 2))
    args = cli.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "queue.lock"
    with path.open("a+b") as lock:
        if not path.stat().st_size:
            lock.write(b"0")
            lock.flush()
        queue(out, lock, args.health_check_hours * 3600)


if __name__ == "__main__":
    main()
