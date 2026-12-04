"""Fit the observation module alone and test it on all held-out validation tiles."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from evaluate_sa_stf_refinement import write_csv
from research_runtime import write_json
from run_sa_stf_training_benchmark import DOMAINS, Patches, config, require_contract, sha
from sa_stf_training_framework import ObservationModel, down, root_mean_square


def anchor_features(fine, coarse):
    f, c = down(fine), down(coarse)
    texture = (down(fine.square()) - f.square()).clamp_min(1e-8).sqrt()
    return torch.cat((f, c, c - f, texture), dim=1)


def dataset(phase):
    feats0, feats3, targets, coarse, weights, keys, domains = [], [], [], [], [], [], []
    for domain in DOMAINS:
        samples = Patches(domain, phase)
        for entry in samples:
            f0, f1, f3, c0, c1, c3 = (entry[k].unsqueeze(0) for k in ("f0", "f1", "f3", "c0", "c1", "c3"))
            feats0.append(anchor_features(f0, c0))
            feats3.append(anchor_features(f3, c3))
            targets.append(down(f1))
            coarse.append(down(c1))
            weights.append((entry["gaps"][0] / entry["gaps"].sum()).reshape(1, 1, 1, 1))
            keys.append(entry["key"])
            domains.append(domain)
        print(phase, domain, len(samples), "real tiles integrated", flush=True)
    packed = tuple(torch.cat(items) for items in (feats0, feats3, targets, coarse, weights))
    return packed, keys, domains


class SharedOperator(nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(1, 21, 1, 1))

    def forward(self, anchors):
        return self.coefficients.expand(anchors.shape[0], -1, *anchors.shape[-2:])


def calibrated_prior(operator, center, early, late, coarse, weight):
    def unpack(features):
        logits, gain, bias = operator(features).split((9, 6, 6), dim=1)
        return 0.7 * center + 0.3 * logits.softmax(dim=1), 1 + 0.25 * gain.tanh(), 0.12 * bias.tanh()

    def spatial(x, kernel):
        return ObservationModel.spatial(x, kernel)

    f0, c0 = early[:, 0:6], early[:, 6:12]
    f3, c3 = late[:, 0:6], late[:, 6:12]
    p0, p3 = unpack(early), unpack(late)
    delta3 = p0[1] * spatial(f3, p0[0]) + p0[2] - c3
    delta0 = p3[1] * spatial(f0, p3[0]) + p3[2] - c0
    kernel, gain = (torch.lerp(a, b, weight) for a, b in zip(p0[:2], p3[:2]))
    confidence = (-torch.lerp(root_mean_square(delta3), root_mean_square(delta0), weight) / 0.12).exp()
    difference = (coarse - torch.lerp(c0, c3, weight)) / gain
    inverse = difference
    for _ in range(2):
        inverse = inverse + 0.8 * (difference - spatial(inverse, kernel))
    prior = torch.lerp(f0, f3, weight) + torch.lerp(difference, inverse, confidence).clamp(-0.45, 0.45)
    return prior.clamp(-1, 1), delta0, delta3


def probe(out):
    frozen = require_contract(out, config())
    torch.manual_seed(42)
    torch.set_num_threads(2)
    train, train_keys, _ = dataset("train")
    valid, val_keys, domains = dataset("val")
    proposal = ObservationModel()
    control = SharedOperator()
    models = {"shared": control, "cross_anchor": proposal.net}
    center = proposal.center
    totals = {}
    for arm, operator in models.items():
        opt = torch.optim.Adam(operator.parameters(), lr=1e-3)
        totals[arm] = []
        for epoch in range(8):
            inds = np.random.default_rng(np.random.SeedSequence([42, epoch])).permutation(len(train_keys))
            running = 0.0
            for ix in np.array_split(inds, (len(inds) + 15) // 16):
                f0, f3, _, c1, weight = (part[ix] for part in train)
                _, e0, e3 = calibrated_prior(operator, center, f0, f3, c1, weight)
                loss = 0.5 * (F.smooth_l1_loss(e0, torch.zeros_like(e0), beta=0.04)
                              + F.smooth_l1_loss(e3, torch.zeros_like(e3), beta=0.04))
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite cross-anchor calibration loss")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                running += len(ix) * float(loss.detach())
            totals[arm].append(running / len(train_keys))
            print(arm, f"epoch {epoch + 1}/8", f"cross-observation loss={totals[arm][-1]:.7f}", flush=True)
    rows = []
    with torch.inference_mode():
        for i, key in enumerate(val_keys):
            early, late, fine, coarse, weight = (p[i:i+1] for p in valid)
            fixed = torch.lerp(early[:, :6], late[:, :6], weight) + coarse - torch.lerp(
                early[:, 6:12], late[:, 6:12], weight,
            )
            errors = {
                "raw_modis": ((coarse - fine) * 0.5).square().mean().item(),
                "fixed_box": ((fixed.clamp(-1, 1) - fine) * 0.5).square().mean().item(),
            }
            for arm, model in models.items():
                pred, e0, e3 = calibrated_prior(model, center, early, late, coarse, weight)
                errors[arm] = ((pred - fine) * 0.5).square().mean().item()
                errors[f"{arm}_anchor"] = ((e0.square() + e3.square()).mean() * 0.125).item()
            errors["fixed_box_anchor"] = (
                ((early[:, :6] - early[:, 6:12]).square() + (late[:, :6] - late[:, 6:12]).square()).mean() * 0.125
            ).item()
            rows.append({"key": key, "dataset": domains[i], **errors})
    summary = {}
    for domain in DOMAINS:
        use = [r for r in rows if r["dataset"] == domain]
        summary[domain] = {k: float(np.mean([r[k] for r in use]) ** 0.5) for k in errors}
        summary[domain]["tiles"] = len(use)
    folder = out / "anchor_calibration_probe"
    folder.mkdir(exist_ok=True)
    csv_path = folder / "validation_tiles.csv"
    write_csv(csv_path, rows)
    write_json(folder / "RESULTS.json", {
        "protocol": frozen, "script_sha256": sha(Path(__file__)), "ledger_sha256": sha(csv_path),
        "seed": 42, "training_tiles_per_epoch": len(train_keys), "epochs": 8,
        "train_loss": totals, "validation": summary,
    })
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    probe(p.parse_args().out.resolve())
