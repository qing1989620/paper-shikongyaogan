"""Train and score the SA-STF framework arms on every frozen LGC and CIA tile."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import fmean
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from evaluate_sa_stf_refinement import write_csv
from research_runtime import replace_with_retry, write_json
from run_flood_diagnostics import (
    ROOT, WORK, StaticConditionCache, compute_metrics, diagnostic_scores, make_masks,
    reflectance, require_digest, sha, stable_seed, unpack,
)
from sa_stf_training_framework import ARMS, AUTHOR, NOISE_NAMESPACE, TrainingFramework
from train_sa_stf_counterfactual import cuda_settings
from train_research_2026 import Patches, now


CONFIG = WORK / "configs/sa_stf_full_training_v1.json"
DOMAINS = ("LGC", "CIA")
FILES = (
    Path(__file__), WORK / "tools/sa_stf_training_framework.py",
    WORK / "tools/sa_stf_counterfactual.py", WORK / "tools/train_research_2026.py",
    WORK / "tools/benchmark_metrics.py", Path(__file__).with_name("run_flood_diagnostics.py"),
    AUTHOR / "Diffusion/Model.py", AUTHOR / "Diffusion/diffusion_res.py",
    AUTHOR / "Diffusion/loss_perceptual.py",
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def config():
    cfg = read(CONFIG)
    if tuple(cfg["arms"]) != tuple(ARMS):
        raise ValueError("The scheduled arms must match their declared implementations")
    return cfg


def contract(cfg):
    datasets = {ROOT / cfg["data_manifest"]}
    datasets.update(Patches(domain, "train").manifest for domain in DOMAINS)
    return {
        "config_sha256": sha(CONFIG),
        "manifests_sha256": {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(datasets)},
        "code_sha256": {
            p.resolve().relative_to(ROOT).as_posix(): sha(p) for p in FILES
        },
        "vgg_sha256": sha(WORK / "checkpoints/external/vgg16_bn-6c64b313.pth"),
        "torch": str(torch.__version__), "numpy": str(np.__version__),
    }


def verify_data(out, cfg):
    source = ROOT / cfg["data_manifest"]
    rows = read_csv(source)
    sizes = Counter((r["dataset"], r["split"]) for r in rows)
    expected = {(d, s): n for d in DOMAINS for s, n in cfg["expected_counts"][d].items()}
    if sizes != expected or len({r["path"] for r in rows}) != len(rows):
        raise ValueError("The data manifest has a missing or repeated tile")
    if any(int(r[k]) != cfg["patch_size"] for r in rows for k in ("height", "width")):
        raise ValueError("Unexpected native patch size")
    for domain in DOMAINS:
        target_sets = {}
        for phase in ("train", "val", "test"):
            selected = [r for r in rows if r["dataset"] == domain and r["split"] == phase]
            targets = {r["target_date"] for r in selected}
            target_sets[phase] = targets
            actual = Patches(domain, phase)
            expected_paths = {ROOT / r["path"] for r in selected}
            if set(actual.files) != expected_paths:
                raise ValueError(f"On-disk files differ from the {domain}/{phase} manifest")
            for r in selected:
                fields = ("prev_date", "target_date", "next_date")
                if any(actual.dates[r["patch_id"]][k] != r[k] for k in fields):
                    raise ValueError("A stored patch has mismatched date metadata")
        known_dates = {r[k] for r in rows if r["dataset"] == domain and r["split"] == "train"
                       for k in ("prev_date", "target_date", "next_date")}
        bad = (known_dates & (target_sets["val"] | target_sets["test"])) | (target_sets["val"] & target_sets["test"])
        if bad:
            raise ValueError(f"Training/holdout target overlap on {domain}: {sorted(bad)}")
    for i, row in enumerate(rows, start=1):
        path = ROOT / row["path"]
        if path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"Unexpected patch byte count: {path}")
        require_digest(path, row["sha256"])
        if i % 256 == 0 or i == len(rows):
            print(f"Data verified {i}/{len(rows)}", flush=True)
    marker = contract(cfg)
    if not marker["vgg_sha256"].startswith("6c64b313"):
        raise ValueError("The author's training feature weights are required")
    write_json(out / "DATA_VERIFIED.json", {**marker, "counts": cfg["expected_counts"], "patches": len(rows)})


def require_contract(out, cfg):
    current = contract(cfg)
    verified = read(out / "DATA_VERIFIED.json")
    if any(verified[k] != v for k, v in current.items()):
        raise ValueError("The verified data, code, or protocol changed")
    return current


def write_checkpoint(path, state):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(state, temp)
    replace_with_retry(temp, path)


def batch(dataset, i):
    sample = dataset[i]
    tensors = {k: v.unsqueeze(0) for k, v in sample.items() if torch.is_tensor(v)}
    obs, truth = unpack(tensors, "cuda")
    return sample, tensors, obs, truth


def epoch_schedule(seed, epoch, tiles):
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    return rng.permutation(tiles).tolist()


def train(out, cfg, arm):
    frozen = require_contract(out, cfg)
    run = out / arm
    run.mkdir(parents=True, exist_ok=True)
    cuda_settings()
    domains = [Patches(domain, "train") for domain in DOMAINS]
    all_tiles = torch.utils.data.ConcatDataset(domains)
    model = TrainingFramework(arm, "cuda", cfg["author_schedule_epochs"], cfg["seed"], training=True)
    model.train()
    model.sampler.loss_pre.eval()
    parameters = model.parameters_to_train()
    optimizer = torch.optim.Adam(parameters, lr=cfg["adam_lr"], foreach=False)
    resume, final = run / "resume.pth", run / "checkpoint.pth"
    stamp = {**frozen, "arm": arm, "parameters": sum(p.numel() for p in parameters), "seed": cfg["seed"]}
    stamp_path = run / "protocol.json"
    if stamp_path.exists() and read(stamp_path) != stamp:
        raise ValueError("This checkpoint belongs to a different training protocol")
    write_json(stamp_path, stamp)
    epoch, cursor, updates, history, partial = 0, 0, 0, [], [0.0, 0.0, 0.0]
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_denoiser_weights(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        epoch, cursor, updates = saved["epoch"], saved["cursor"], saved["updates"]
        history, partial = saved["history"], saved["partial"]
        print(f"{arm} resumed at epoch {epoch + 1}, completed {cursor} tiles", flush=True)
        del saved
    total, micro = len(all_tiles), cfg["effective_batch"]
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    optimizer.zero_grad(set_to_none=True)
    while epoch < cfg["epochs"]:
        order = epoch_schedule(cfg["seed"], epoch, total)
        for position in range(cursor, total):
            sample, _, obs, truth = batch(all_tiles, order[position])
            draw = stable_seed(f"{cfg['seed']}/{epoch}/{sample['key']}", 0, f"{NOISE_NAMESPACE}_train")
            gen = torch.Generator(device="cuda").manual_seed(draw)
            clock = torch.randint(0, 100, (1,), device="cuda", generator=gen)
            noise = torch.randn(truth.shape, device="cuda", generator=gen)
            count = min(micro, total - position // micro * micro)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, base, cross = model.training_loss(obs, truth, clock, noise, epoch)
            if not torch.isfinite(loss):
                raise ValueError(f"Non-finite loss on {arm}/{sample['key']}")
            (loss / count).backward()
            for k, value in enumerate((loss, base, cross)):
                partial[k] += float(value.detach())
            cursor = position + 1
            if cursor % micro != 0 and cursor != total:
                continue
            torch.nn.utils.clip_grad_norm_(parameters, cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            updates += 1
            finished_epoch = cursor == total
            if cursor % 32 == 0 or finished_epoch:
                progress = {
                    "arm": arm, "epoch": epoch + 1, "epochs": cfg["epochs"], "tiles_seen_this_epoch": cursor,
                    "tiles_per_epoch": total, "optimizer_updates": updates,
                    "mean_loss": partial[0] / cursor, "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
                    "elapsed_s_this_process": time.monotonic() - start, "updated_cst": now(),
                }
                write_json(run / "progress.json", progress)
                print(f"{arm} epoch {epoch + 1}/{cfg['epochs']} tiles {cursor}/{total} "
                      f"updates {updates} loss {progress['mean_loss']:.6f}", flush=True)
            if finished_epoch:
                history.append({
                    "epoch": epoch + 1, "samples": total, "optimizer_updates": updates,
                    "loss": partial[0] / total, "author_loss": partial[1] / total, "cross_loss": partial[2] / total,
                    "permutation_sha256": hashlib.sha256(np.array(order, dtype="<i4").tobytes()).hexdigest(),
                })
                epoch, cursor, partial = epoch + 1, 0, [0.0, 0.0, 0.0]
            if finished_epoch or updates % cfg["checkpoint_every_updates"] == 0:
                write_checkpoint(resume, {
                    "epoch": epoch, "cursor": cursor, "updates": updates, "partial": partial, "history": history,
                    "weights": model.denoiser_weights(), "optimizer": optimizer.state_dict(),
                })
        if cursor != 0:
            raise RuntimeError("Training did not finish its last accumulation window")
    if updates != cfg["epochs"] * math.ceil(total / micro) or len(history) != cfg["epochs"]:
        raise ValueError("The training ledger did not cover all patch exposures and updates")
    write_checkpoint(final, model.denoiser_weights())
    log = run / "epochs.csv"
    write_csv(log, history)
    write_json(run / "TRAIN_COMPLETE.json", {
        "checkpoint_sha256": sha(final), "protocol_sha256": sha(stamp_path), "history_sha256": sha(log),
        "epochs": epoch, "training_samples": total * epoch, "optimizer_updates": updates, "completed_cst": now(),
    })


def select_evaluation(cfg, phase, arm):
    for domain in DOMAINS:
        dataset = Patches(domain, phase)
        ids = range(len(dataset))
        if arm == "published":
            eligible = set(cfg["published_reference_groups"][domain])
            ids = [i for i in ids if dataset.dates[dataset.files[i].stem]["group"] in eligible]
        yield domain, dataset, ids


def arm_checkpoint(out, arm, domain):
    if arm == "published":
        weights = WORK / f"checkpoints/external/sa_stf_{domain.lower()}.pth"
        return weights, sha(weights)
    run = out / arm
    done = read(run / "TRAIN_COMPLETE.json")
    weights = run / "checkpoint.pth"
    require_digest(weights, done["checkpoint_sha256"])
    return weights, done["checkpoint_sha256"]


def score_rows(results):
    dates = defaultdict(list)
    for row in results:
        dates[row["dataset"], row["date"], int(row["repeat"])].append(row)
    out = []
    for (domain, date, repeat), data in sorted(dates.items()):
        cells = sum(int(r["event_pixels"]) for r in data)
        stable = sum(int(r["stable_pixels"]) for r in data)
        pixels = sum(int(r["spatial_pixels"]) for r in data)
        rmse = math.sqrt(sum(float(r["rmse"])**2 * int(r["spatial_pixels"]) for r in data) / pixels)
        def optional(key):
            vals = [float(r[key]) for r in data if r[key] not in ("", None)]
            return fmean(vals) if vals else None
        out.append({
            "dataset": domain, "date": date, "repeat": repeat, "tiles": len(data), "spatial_pixels": pixels,
            "scene_rmse": rmse, "mean_tile_ssim": optional("ssim"), "mean_tile_sam_rad": optional("sam_rad"),
            "event_pixels": cells,
            "event_recall": sum(int(r["event_recalled_pixels"]) for r in data) / cells if cells else None,
            "stable_rmse": math.sqrt(sum(float(r["stable_error_pixel_mse_sum"]) for r in data) / stable)
            if stable else None,
        })
    return out


def evaluate(out, cfg, phase, arm):
    frozen = require_contract(out, cfg)
    if phase != "test" and arm == "published":
        raise ValueError("Published domain weights are scored only on their documented test date")
    cuda_settings()
    folder = out / arm / phase
    folder.mkdir(parents=True, exist_ok=True)
    repeats = cfg[f"{'validation' if phase == 'val' else 'test'}_draws"]
    selected = list(select_evaluation(cfg, phase, arm))
    stamp = {
        **frozen, "arm": arm, "split": phase, "draws": repeats, "noise_namespace": NOISE_NAMESPACE,
        "sampling_steps": cfg["sampling_steps"],
        "checkpoint_sha256": {domain: arm_checkpoint(out, arm, domain)[1] for domain in DOMAINS},
    }
    stamp_path = folder / "protocol.json"
    if stamp_path.exists() and read(stamp_path) != stamp:
        raise ValueError("The evaluation journal belongs to a different protocol")
    write_json(stamp_path, stamp)
    ledger = folder / "per_tile.csv"
    results = read_csv(ledger) if ledger.exists() else []
    completed = {(r["key"], int(r["repeat"])) for r in results}
    if len(completed) != len(results):
        raise ValueError("Duplicate prediction records in the evaluation journal")
    count = sum(len(ids) for _, _, ids in selected) * len(repeats)
    with torch.inference_mode():
        for domain, dataset, ids in selected:
            weights, _ = arm_checkpoint(out, arm, domain)
            model = TrainingFramework(
                "native" if arm == "published" else arm, "cuda", cfg["author_schedule_epochs"],
                cfg["seed"], training=False, external=weights if arm == "published" else None,
            ).eval()
            if arm != "published":
                model.load_denoiser_weights(torch.load(weights, map_location="cpu", weights_only=True))
            cache = StaticConditionCache(model.sampler.model_x0)
            cache.enabled = True
            nfe = [0]

            def call_count(_module, _args, _output):
                nfe[0] += 1

            model.sampler.model_x0.register_forward_hook(call_count)
            for index in ids:
                sample, tensors, obs, truth = batch(dataset, index)
                key = sample["key"]
                if all((key, repeat) in completed for repeat in repeats):
                    continue
                y = reflectance(truth[0])
                masks = make_masks(tensors, y)
                cache.clear()
                for repeat in repeats:
                    if (key, repeat) in completed:
                        continue
                    draw = stable_seed(key, repeat, NOISE_NAMESPACE)
                    nfe[0] = 0
                    prediction = reflectance(model.sample(obs, draw)[0])
                    if nfe[0] != cfg["sampling_steps"] or not np.isfinite(prediction).all():
                        raise ValueError(f"Invalid prediction for {arm}/{key}/{repeat}")
                    metrics = compute_metrics(prediction, y, ergas_ratio=1 / 16)
                    metrics.update(diagnostic_scores(prediction, y, masks, None))
                    results.append({
                        "key": key, "dataset": domain, "date": sample["date"], "repeat": repeat, "noise_seed": draw,
                        "nfe": nfe[0], "spatial_pixels": y.shape[0] * y.shape[1],
                        **{k: v if math.isfinite(v) else None for k, v in metrics.items()},
                    })
                    if len(results) % 12 == 0:
                        write_csv(ledger, results)
                        print(f"{arm} {phase} {len(results)}/{count} draws", flush=True)
            cache.clear()
            del model, cache
    if count != len(results):
        raise ValueError("Missing evaluated tiles")
    write_csv(ledger, results)
    date_path = folder / "per_date.csv"
    write_csv(date_path, score_rows(results))
    write_json(folder / "EVAL_COMPLETE.json", {
        "rows": count, "ledger_sha256": sha(ledger), "per_date_sha256": sha(date_path),
        "protocol_sha256": sha(stamp_path), "completed_cst": now(),
    })


def summarize(out, cfg):
    require_contract(out, cfg)
    all_rows = []
    for phase in ("val", "test"):
        identities = None
        for arm in (*ARMS, *(("published",) if phase == "test" else ())):
            folder = out / arm / phase
            marker = read(folder / "EVAL_COMPLETE.json")
            for name, field in (("per_tile.csv", "ledger_sha256"), ("per_date.csv", "per_date_sha256"),
                                ("protocol.json", "protocol_sha256")):
                require_digest(folder / name, marker[field])
            tiles = read_csv(folder / "per_tile.csv")
            identity = {(r["key"], r["repeat"], r["noise_seed"], r["nfe"], r["spatial_pixels"]) for r in tiles}
            if len(identity) != len(tiles):
                raise ValueError("Duplicated evaluation keys")
            if identities is None:
                identities = identity
            if (arm != "published" and identity != identities) or not identity.issubset(identities):
                raise ValueError("The models did not evaluate paired tiles, noise draws, and steps")
            date_rows = read_csv(folder / "per_date.csv")
            for domain in DOMAINS:
                selection = [r for r in date_rows if r["dataset"] == domain]
                all_rows.append({
                    "arm": arm, "split": phase, "dataset": domain,
                    "dates": len({r["date"] for r in selection}),
                    "mean_scene_rmse": fmean(float(r["scene_rmse"]) for r in selection),
                    "mean_tile_ssim": fmean(float(r["mean_tile_ssim"]) for r in selection),
                })
    write_csv(out / "summary.csv", all_rows)
    write_json(out / "COMPLETE.json", {"completed_cst": now(), "summary_sha256": sha(out / "summary.csv")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("verify_data", "train", "evaluate", "summarize"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arm", choices=(*ARMS, "published"))
    parser.add_argument("--split", choices=("val", "test"))
    args = parser.parse_args()
    cfg = config()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "verify_data":
        verify_data(out, cfg)
    elif args.stage == "train" and args.arm in ARMS:
        train(out, cfg, args.arm)
    elif args.stage == "evaluate" and args.split and args.arm:
        evaluate(out, cfg, args.split, args.arm)
    elif args.stage == "summarize":
        summarize(out, cfg)
    else:
        parser.error("Training needs a trainable arm, and evaluation needs an arm and split")


if __name__ == "__main__":
    main()
