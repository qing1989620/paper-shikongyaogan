"""Measure response to real target-day swaps with both reference pairs fixed."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import fmean

import torch

from evaluate_sa_stf_counterfactual import ALL, LGCScene, published_or_trained, tiles
from evaluate_sa_stf_refinement import write_csv
from run_flood_diagnostics import COARSE_CHANGE, atomic_json, sha, stable_seed
from sa_stf_counterfactual import INPUTS, down
from train_sa_stf_counterfactual import cuda_settings, model_call


DATE_TRIPLES = (
    ("2004-12-12", "2004-12-28", "2005-03-02"),
    ("2004-12-12", "2005-02-14", "2005-03-02"),
)
NOISE_DOMAIN = "sa_stf_trained_v1_real_response"


def center_observations(tile):
    return {key: tile[key][None, :, 64:192, 64:192].contiguous().to("cuda")
            for key in INPUTS}


def compare(estimate, truth, mask):
    error = ((estimate - truth) ** 2).mean(dim=1, keepdim=True)
    return {
        "all_rmse": float(error.mean().sqrt()),
        "active_rmse": float(error[mask].mean().sqrt()) if mask.any() else None,
        "signal_dot": float((estimate * truth).sum()),
        "signal_sq": float(truth.square().sum()),
    }


def diagnose(root, seed):
    cuda_settings()
    early, late = (LGCScene(dates) for dates in DATE_TRIPLES)
    if early.tiles != late.tiles:
        raise ValueError("The two target dates must share the spatial grid")
    records, checkpoints = [], {}
    with torch.inference_mode():
        for arm in (*ALL, "observed_modis"):
            sampler = None
            if arm != "observed_modis":
                sampler, _, checkpoints[arm] = published_or_trained(root, seed, arm)
                time = torch.full((1,), sampler.timesteps - 1, device="cuda", dtype=torch.long)
            for idx in tiles(early):
                a, b = early[idx], late[idx]
                before, after = center_observations(a), center_observations(b)
                if any(not torch.equal(before[k], after[k]) for k in INPUTS if k != "c1"):
                    raise ValueError("Only the target MODIS image may change")
                signal = down((b["f1"] - a["f1"])[None, :, 64:192, 64:192].to("cuda")) * 0.5
                modis = down(after["c1"] - before["c1"]) * 0.5
                mask = modis.square().mean(dim=1, keepdim=True).sqrt() >= COARSE_CHANGE
                draw = stable_seed(a["key"], 0, NOISE_DOMAIN)
                response = modis
                if sampler is not None:
                    gen = torch.Generator(device="cuda").manual_seed(draw)
                    noise = torch.randn(before["c1"].shape, device="cuda", generator=gen)
                    p0, _ = model_call(sampler, before["c1"] + noise, time, before)
                    p1, _ = model_call(sampler, after["c1"] + noise, time, after)
                    response = down(p1[0] - p0[0]) * 0.5
                if not torch.isfinite(response).all():
                    raise ValueError(f"Non-finite response for {arm}/{a['key']}")
                records.append({"arm": arm, "tile": a["key"], "noise_seed": draw,
                                "active_cells": int(mask.sum()), **compare(response, signal, mask)})
            print(arm, "24 matched real target-day pairs", flush=True)
            del sampler

    values = {}
    for arm in (*ALL, "observed_modis"):
        rows = [r for r in records if r["arm"] == arm]
        active = [r["active_rmse"] for r in rows if r["active_rmse"] is not None]
        values[arm] = {
            "tiles": len(rows), "tiles_with_active_cells": len(active),
            "active_cells": sum(r["active_cells"] for r in rows),
            "mean_tile_response_rmse": fmean(r["all_rmse"] for r in rows),
            "mean_active_tile_response_rmse": fmean(active) if active else None,
            "gain": sum(r["signal_dot"] for r in rows) / sum(r["signal_sq"] for r in rows),
        }
    folder = root / f"seed{seed}" / "evaluation"
    ledger = folder / "real_target_swap.csv"
    write_csv(ledger, records)
    atomic_json(folder / "real_target_swap.json", {
        "date_triples": DATE_TRIPLES, "source_sha256": early.source_sha256 | late.source_sha256,
        "checkpoint_sha256": checkpoints, "nfe_per_image": 1, "terminal_index": 99,
        "noise_namespace": NOISE_DOMAIN, "active_threshold": COARSE_CHANGE, "results": values,
        "ledger_sha256": sha(ledger), "script_sha256": sha(Path(__file__)),
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    diagnose(args.out, args.seed)
