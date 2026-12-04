"""Endpoint controls and real-event losses for the frozen SA-STF benchmark."""

from __future__ import annotations

import numpy as np
import torch

from run_flood_diagnostics import (
    COARSE_CHANGE, FINE_CHANGE, STABLE_ANCHORS, STABLE_TARGET,
    diagnostic_scores, rms,
)
from sa_stf_training_framework import TrainingFramework, down, root_mean_square, split, up


TRAIN_ARMS = (
    "endpoint_only",
    "single_clock",
    "split_event_signed",
    "split_event_l1",
)
THRESHOLDS_MILLI = (*range(0, 202, 2), 250, 300, 400, 500, 750, 1000, 2000)


def masked_mean(error, mask, minimum):
    return (error * mask).sum() / mask.sum().clamp_min(minimum)


def event_targets(obs, target):
    # Training and the evaluation mask use the same cutoffs. The network tensors
    # have twice the reflectance range used by the evaluation code.
    fraction = (obs["gaps"][:, :1] / obs["gaps"].sum(dim=1, keepdim=True))[..., None, None]
    f0, f3 = obs["f0"], obs["f3"]
    anchor = torch.lerp(f0, f3, fraction)
    coarse_change = down(obs["c1"] - torch.lerp(obs["c0"], obs["c3"], fraction))
    strength = root_mean_square(coarse_change)
    active = strength >= 2 * COARSE_CHANGE
    agreement = root_mean_square(f3 - f0) <= 2 * STABLE_ANCHORS
    d0, d3 = root_mean_square(target - f0), root_mean_square(target - f3)
    delta = target - anchor
    deviation = root_mean_square(delta)
    event = (up(active) & agreement & (deviation >= 2 * FINE_CHANGE)
             & (torch.minimum(d0, d3) >= 2 * FINE_CHANGE))
    stable = (up(strength <= 2 * STABLE_TARGET) & agreement
              & (torch.maximum(d0, d3) <= 2 * STABLE_TARGET) & (deviation <= 2 * STABLE_TARGET))
    return anchor, delta, deviation, active, event, stable


def event_supervision(pred, target, obs, signed):
    with torch.no_grad():
        anchor, delta, magnitude, active, event, stable = event_targets(obs, target)
    error = pred - target
    event_error = error.abs().mean(dim=1, keepdim=True)
    if signed:
        direction = delta / magnitude.clamp_min(2 * FINE_CHANGE)
        projection_error = (error * direction).mean(dim=1, keepdim=True).abs()
        event_error = 0.5 * (event_error + projection_error)
    local = masked_mean(event_error, event, 64)
    coarse = masked_mean(down(error).abs().mean(dim=1, keepdim=True), active, 8)
    stable_excursion = (root_mean_square(pred - anchor) - 2 * STABLE_TARGET).relu()
    quiet = masked_mean(stable_excursion, stable, 256)
    return 0.35 * local + 0.10 * coarse + 0.15 * quiet


class TerminalEventFramework(TrainingFramework):
    """Add new arms while retaining the original model and checkpoint loader."""

    def __init__(self, arm, device, epochs, seed, *, training, external=None):
        self.terminal_arm = arm
        base = "native" if arm == "endpoint_only" else "split_diffusion" if arm in TRAIN_ARMS else arm
        super().__init__(base, device, epochs, seed, training=training, external=external)
        if arm == "endpoint_only":
            alpha, beta = self.sampler.alphas_cumsum, self.sampler.betas_cumsum
            self.register_buffer("terminal_drift", alpha / alpha[-1])
            self.register_buffer("terminal_noise", beta / beta[-1])
        if arm == "single_clock":
            # Identical terminal distribution and loss as the split model.
            self.signal[:, 0].copy_(self.signal[:, 1])
            self.noise_level[:, 0].copy_(self.noise_level[:, 1])

    def q_state(self, target, center, t, noise):
        if self.terminal_arm != "endpoint_only":
            return super().q_state(target, center, t, noise)
        alpha = self.terminal_drift[t, None, None, None]
        beta = self.terminal_noise[t, None, None, None]
        return center + (1 - alpha) * (target - center) + beta * noise

    def estimate(self, state, t, obs):
        if self.terminal_arm != "endpoint_only":
            return super().estimate(state, t, obs)
        time = (
            self.terminal_drift[t, None] * self.sampler.timesteps,
            self.terminal_noise[t, None] * self.sampler.timesteps,
        )
        return self.sampler.model_x0(state, time, *(obs[k] for k in ("c1", "c0", "f0", "c3", "f3")))

    def reverse(self, state, pred, center, i, j):
        if self.terminal_arm != "endpoint_only":
            return super().reverse(state, pred, center, i, j)
        ratio = self.terminal_noise[j] / self.terminal_noise[i]
        drift = self.terminal_drift[j] - ratio * self.terminal_drift[i]
        return ratio * state + (1 - ratio) * pred + drift * (center - pred)

    def training_loss(self, obs, target, t, noise, epoch):
        if self.terminal_arm not in ("split_event_l1", "split_event_signed"):
            return super().training_loss(obs, target, t, noise, epoch)
        center, cross_loss = self.origin(obs)
        state = self.q_state(target, center, t, noise)
        pred, features, early, late = (part.float() for part in self.estimate(state, t, obs))
        base, _ = self.sampler.get_loss(target, pred, features, early, late, epoch, 1e-4)
        coarse, detail = split(pred - target)
        extra = event_supervision(pred, target, obs, self.terminal_arm == "split_event_signed")
        total = base + 0.25 * coarse.abs().mean() + 0.10 * detail.abs().mean() + extra
        return total, base.detach(), cross_loss.detach()


def diagnostic_with_sweep(pred, truth, masks, saf):
    metrics = diagnostic_scores(pred, truth, masks, saf)
    change = rms(pred - masks[0])
    thresholds = np.asarray(THRESHOLDS_MILLI, dtype=change.dtype) / 1000
    for label, mask in (("event", masks[3]), ("stable", masks[4])):
        values = np.sort(change[mask])
        counts = len(values) - np.searchsorted(values, thresholds, side="left")
        metrics.update({f"{label}_ge_{n}": int(count) for n, count in zip(THRESHOLDS_MILLI, counts)})
    if metrics["event_ge_60"] != metrics["event_recalled_pixels"] or metrics["stable_ge_60"] != metrics["stable_false_alarm_pixels"]:
        raise ValueError("The threshold sweep disagrees with the fixed benchmark threshold")
    return metrics
