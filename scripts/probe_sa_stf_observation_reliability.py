"""Test target-supervised observation reliability on both full development sets."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_sa_stf_refinement import write_csv
from probe_sa_stf_real_anchor_calibration import dataset
from research_runtime import write_json
from run_sa_stf_training_benchmark import DOMAINS, config, require_contract, sha


def inputs(packed):
    early, late, target, observed, weight = packed
    high = torch.lerp(early[:, :6], late[:, :6], weight)
    low = torch.lerp(early[:, 6:12], late[:, 6:12], weight)
    anchored = (high + observed - low).clamp(-1, 1)
    context = torch.cat((early, late, observed, anchored,
                         weight.expand(-1, 1, *observed.shape[-2:])), dim=1)
    return context, observed, anchored, target


class Observe(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(61, 32, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(32, 18, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, context, observed, anchored):
        obs_scale, anchor_scale, bias = self.net(context).chunk(3, dim=1)
        obs_scale, anchor_scale = (0.008 + 0.252 * x.sigmoid() for x in (obs_scale, anchor_scale))
        raw_weight = anchor_scale.square() / (obs_scale.square() + anchor_scale.square())
        estimate = raw_weight * observed + (1 - raw_weight) * anchored + bias.tanh() * 0.22
        return estimate.clamp(-1, 1), obs_scale, anchor_scale, raw_weight


def scale_nll(scale, error):
    return (scale.log() + 0.5 * (error / scale).square()).mean()


def run(out):
    frozen = require_contract(out, config())
    torch.manual_seed(42)
    torch.set_num_threads(2)
    train, train_keys, _ = dataset("train")
    valid, val_keys, domains = dataset("val")
    training = inputs(train)
    validation = inputs(valid)
    del train, valid
    origin = Observe()
    models = {arm: copy.deepcopy(origin) for arm in ("end_to_end", "explicit_variance")}
    history = {}
    for arm, model in models.items():
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        history[arm] = []
        for epoch in range(10):
            order = np.random.default_rng(np.random.SeedSequence([42, epoch])).permutation(len(train_keys))
            losses = []
            for index in np.array_split(order, (len(order) + 31) // 32):
                context, observed, anchored, target = (x[index] for x in training)
                pred, s0, s1, _ = model(context, observed, anchored)
                loss = F.smooth_l1_loss(pred, target, beta=0.04)
                if arm == "explicit_variance":
                    loss = loss + 0.003 * (scale_nll(s0, observed - target) + scale_nll(s1, anchored - target))
                if not torch.isfinite(loss):
                    raise ValueError("The likelihood or reconstruction diverged")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                losses.append([len(index), float(loss.detach())])
            history[arm].append(sum(n * x for n, x in losses) / len(train_keys))
            print(arm, f"{epoch + 1}/10", f"loss={history[arm][-1]:.7f}", flush=True)

    metrics = {}
    with torch.inference_mode():
        context, observed, anchored, target = validation

        def rmse_value(x):
            return ((x - target) * 0.5).square().mean(dim=(1, 2, 3)).numpy()

        metrics["raw_modis"] = rmse_value(observed)
        metrics["fixed_anchors"] = rmse_value(anchored)
        for arm, model in models.items():
            estimate, s0, s1, gate = model(context, observed, anchored)
            metrics[arm] = rmse_value(estimate)
            metrics[f"{arm}_raw_weight"] = gate.mean(dim=(1, 2, 3)).numpy()
            metrics[f"{arm}_obs_scale_error"] = (s0 - (observed - target).abs()).abs().mean(dim=(1, 2, 3)).numpy()
            metrics[f"{arm}_anchor_scale_error"] = (s1 - (anchored - target).abs()).abs().mean(dim=(1, 2, 3)).numpy()

    folder = out / "anchor_reliability_probe"
    folder.mkdir(exist_ok=True)
    path = folder / "validation_tiles.csv"
    write_csv(path, [{"key": key, "dataset": domains[i], **{k: float(v[i]) for k, v in metrics.items()}}
                     for i, key in enumerate(val_keys)])
    names = ("raw_modis", "fixed_anchors", *models)
    summary = {}
    for domain in DOMAINS:
        keep = np.array([d == domain for d in domains])
        summary[domain] = {"tiles": int(keep.sum()), "rmse": {
            k: float(metrics[k][keep].mean() ** 0.5) for k in names
        }, "mean_preference_for_raw": {k: float(metrics[f"{k}_raw_weight"][keep].mean()) for k in models}}
    write_json(folder / "RESULTS.json", {
        "protocol": frozen, "script_sha256": sha(Path(__file__)), "ledger_sha256": sha(path),
        "seed": 42, "training_tiles_per_epoch": len(train_keys), "epochs": 10, "history": history,
        "validation": summary, "fitting_scope": "development after observation-only calibration diagnostic",
    })
    print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args().out.resolve())
