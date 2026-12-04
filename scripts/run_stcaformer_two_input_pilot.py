"""Run an SA-STF-independent, two-observation refinement pilot on STCAFormer."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torch.nn import functional as F
from torch.utils.data import DataLoader

from evaluate_sa_stf_refinement import paired_block_interval, refiner_from_batch, scores, write_csv
from probe_stcaformer_runtime import SOURCES, UPSTREAM, author_network
from run_flood_diagnostics import Patches, atomic_json, make_masks, reflectance, sha
from stf_observation_refinement import box, cells, lift, norm, zero_mean
from summarize_diagnostic_runs import flood_measurements, read_csv

SEED = 42
CROP = 96
TRAIN_STEPS = 256
MODES = ("original", "two_input_detail", "misplaced_detail")


def lowpass(x, sigma):
    return gaussian_filter(x, (sigma, sigma, 0), mode="reflect")


def new_detail(pred, early, coarse_target):
    """Use the same two observed images as the backbone."""
    early_low, pred_low = lowpass(early, 1.6), lowpass(pred, 1.6)
    template, existing = early - early_low, pred - pred_low
    # Remove spatially slow cross-sensor offsets before checking local structure.
    coarse_diff = box(coarse_target - early)
    local_disagreement = coarse_diff - lowpass(coarse_diff, 1.0)
    gate = np.clip(lift(np.exp(-(norm(local_disagreement) / 0.022)**2)), 0, 1)
    appearance = np.exp(-(norm(early_low - pred_low) / 0.065)**2)
    return zero_mean(0.65 * gate * appearance * (template - existing))


def train(model, dataset, root):
    rng = np.random.default_rng(SEED)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    order = rng.choice(len(dataset), TRAIN_STEPS, replace=False)
    losses = []
    model.train()
    for step, index in enumerate(order, start=1):
        sample = dataset[int(index)]
        row, col = rng.integers(0, 11, size=2) * 16
        image = [((sample[k][:, row:row+CROP, col:col+CROP] + 1) * 0.5).unsqueeze(0).to("cuda")
                 for k in ("f0", "c1", "f1")]
        optimizer.zero_grad(set_to_none=True)
        loss = F.l1_loss(model(*image[:2]), image[2])
        if not torch.isfinite(loss):
            raise ValueError("Non-finite loss in STCAFormer training")
        loss.backward()
        optimizer.step()
        losses.append({"step": step, "training_key": sample["key"], "row": row, "col": col, "loss": float(loss.detach())})
        if step % 32 == 0:
            print(f"STCAFormer warm-up {step}/{TRAIN_STEPS} MAE {fmean(r['loss'] for r in losses[-32:]):.5f}", flush=True)
    tmp = root / "checkpoint.tmp"
    torch.save(model.state_dict(), tmp)
    tmp.replace(root / "checkpoint.pth")
    write_csv(root / "training.csv", losses)


@torch.inference_mode()
def evaluate(model, dataset, root):
    loader = DataLoader(dataset, batch_size=1, num_workers=0)
    ledger = []
    model.eval()
    largest_mean_delta = 0.0
    for number, batch in enumerate(loader, start=1):
        inputs = [F.pad((batch[key].to("cuda") + 1) * 0.5, (16, 16, 16, 16), mode="reflect")
                  for key in ("f0", "c1")]
        pred = model(*inputs)[0, :, 16:-16, 16:-16].permute(1, 2, 0).cpu().numpy()
        detail = new_detail(pred, reflectance(batch["f0"][0]), reflectance(batch["c1"][0]))
        displaced = np.roll(cells(detail), (5, 7), axis=(1, 3)).reshape(detail.shape)
        truth = reflectance(batch["f1"][0])
        masks = make_masks(batch, truth)
        refiner = refiner_from_batch(batch)  # Observation-space diagnostic only.
        for mode, result in zip(MODES, (pred, pred + detail, pred + displaced), strict=True):
            delta = float(np.max(np.abs(box(result) - box(pred))))
            if delta > 2e-6 or not np.isfinite(result).all():
                raise ValueError("Invalid STCAFormer refinement or unequal coarse mean")
            largest_mean_delta = max(largest_mean_delta, delta)
            ledger.append({"key": batch["key"][0], "date": batch["date"][0], "model": mode,
                           **scores(result, truth, masks, refiner)})
        if number % 20 == 0:
            print(f"STCAFormer flood {number}/{len(dataset)} tiles", flush=True)
    output = root / "per_patch.csv"
    write_csv(output, ledger)
    rows = read_csv(output)
    reference = {r["key"]: float(r["rmse"]) for r in rows if r["model"] == "original"}
    summary = []
    for mode in MODES:
        items = [r for r in rows if r["model"] == mode]
        if len(items) != 120 or {r["key"] for r in items} != reference.keys():
            raise ValueError("Incomplete STCAFormer pairs")
        m = flood_measurements(items, items, repeats=1)
        lo, hi = paired_block_interval(items, reference)
        summary.append({"model": mode, "tiles": len(items), "mean_rmse": m["mean_rmse"],
                        "delta_rmse": fmean(float(r["rmse"]) - reference[r["key"]] for r in items),
                        "rmse_ci_low": lo, "rmse_ci_high": hi, "mean_ssim": m["mean_ssim"],
                        "boundary_f1": m["local_boundary_f1"], "event_recall": m["event_recall"],
                        "event_rmse": m["event_rmse"], "stable_rmse": m["stable_rmse"]})
    write_csv(root / "summary.csv", summary)
    return largest_mean_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    train_set, test_set = Patches("LGC", "train"), Patches("LGC", "test")
    if ({v[k] for v in train_set.dates.values() for k in ("prev_date", "target_date", "next_date")}
            & {r["target_date"] for r in test_set.dates.values()}):
        raise ValueError("The training dates contain a flood test target")
    model = author_network().to("cuda")
    started = time.monotonic()
    train(model, train_set, args.out)
    largest_delta = evaluate(model, test_set, args.out)
    atomic_json(args.out / "COMPLETE.json", {
        "scope": "our short two-observation training pilot using the published architecture",
        "seed": SEED, "train_updates": TRAIN_STEPS, "train_crop": CROP, "batch_size": 1,
        "train_optimizer": "Adam 1e-4", "training_loss": "MAE", "eval_crop": 256,
        "inputs": ["f0", "c1"], "test_patches": 120, "test_target": "2005-01-13",
        "max_coarse_mean_difference": largest_delta, "runtime_seconds": time.monotonic() - started,
        "manifest_sha256": sha(train_set.manifest), "script_sha256": sha(Path(__file__)),
        "checkpoint_sha256": sha(args.out / "checkpoint.pth"),
        "arch_sources_sha256": {name: sha(UPSTREAM / name) for name in SOURCES},
        "ledger_sha256": sha(args.out / "per_patch.csv"),
        "summary_sha256": sha(args.out / "summary.csv"),
    })


if __name__ == "__main__":
    main()
