"""Target-date amplitude and zero-mean spatial updates for an STF prediction.

All arrays are co-gridded HWC reflectance. A 16-pixel box is an effective
analysis operator for these resampled inputs, independent of native sensor PSF.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import zoom

MODES = ("original", "uncalibrated_mean", "calibrated_mean", "dual_anchor_detail", "displaced_detail")
INPUTS = ("f0", "f3", "c0", "c1", "c3")
CELL = 16
MEAN_STEP = 0.65
DETAIL_STEP = 0.55


def cells(x):
    h, w, *bands = x.shape
    return x.reshape(h // CELL, CELL, w // CELL, CELL, *bands)


def box(x):
    return cells(x).mean(axis=(1, 3))


def expand(x):
    return x.repeat(CELL, 0).repeat(CELL, 1)


def zero_mean(x):
    return x - expand(box(x))


def norm(x):
    return np.sqrt(np.mean(x**2, axis=-1, keepdims=True))


def lift(coarse):
    """Linear lift with exact per-cell conservation."""
    smooth = zoom(coarse, (CELL, CELL, 1), order=1, mode="nearest", grid_mode=True, prefilter=False)
    return smooth + expand(coarse - box(smooth))


def anchored_gain(coarse_gap, fine_gap):
    """Fit bounded band gains to the two anchor dates using Huber IRLS."""
    x = coarse_gap.reshape(-1, coarse_gap.shape[-1])
    y = fine_gap.reshape(-1, fine_gap.shape[-1])
    ridge = len(x) * 0.012**2
    gain = np.ones(x.shape[1], dtype=np.float32)
    for _ in range(3):
        error = gain * x - y
        huber = 0.005 + np.median(np.abs(error), axis=0)
        weight = np.minimum(1, 1.5 * huber / (np.abs(error) + 1e-7))
        gain = np.clip((np.sum(weight * x * y, axis=0) + ridge) /
                       (np.sum(weight * x**2, axis=0) + ridge), 0.5, 1.5)
    return gain


class ObservationRefiner:
    """Calibrate the coarse temporal change with the two known fine observations."""

    def __init__(self, observations, fraction):
        if set(observations) != set(INPUTS):
            raise ValueError("Expected only the five legal fine and coarse observations")
        self.early = observations["f0"]
        self.late = observations["f3"]
        shape = self.early.shape
        if (len(shape) != 3 or shape[-1] != 6 or shape[0] % CELL or shape[1] % CELL
                or not 0 < fraction < 1):
            raise ValueError("Invalid reflectance shape or temporal fraction")
        if any(a.shape != shape or not np.isfinite(a).all() for a in observations.values()):
            raise ValueError("Inputs must be finite and co-registered")

        early_c, target_c, late_c = (box(observations[k]) for k in ("c0", "c1", "c3"))
        early_f, late_f = box(self.early), box(self.late)
        self.anchor_mean = (1 - fraction) * early_f + fraction * late_f
        self.coarse_change = target_c - ((1 - fraction) * early_c + fraction * late_c)
        coarse_gap, fine_gap = late_c - early_c, late_f - early_f
        self.gain = anchored_gain(coarse_gap, fine_gap)
        disagreement = fine_gap - self.gain * coarse_gap
        spread = 0.006 + np.median(norm(disagreement)) + 0.35 * norm(disagreement)
        self.target_change = self.gain * self.coarse_change
        signal = norm(self.target_change)
        self.confidence = signal**2 / (signal**2 + spread**2)
        self.direction = self.target_change / (signal + 1e-7)
        self.detail_budget = DETAIL_STEP * np.minimum(signal, 0.06) * self.confidence

    def mean_update(self, prediction, calibrated):
        if prediction.shape != self.early.shape:
            raise ValueError("Prediction and observations use different grids")
        target = self.target_change if calibrated else self.coarse_change
        residual = target - (box(prediction) - self.anchor_mean)
        limited = residual * np.minimum(1, 0.04 / (norm(residual) + 1e-7))
        return lift(MEAN_STEP * self.confidence * limited)

    def detail_update(self, prediction, displaced=False):
        direction = expand(self.direction)
        early_evidence = np.mean((prediction - self.early) * direction, axis=-1)
        late_evidence = np.mean((prediction - self.late) * direction, axis=-1)
        common = np.maximum(np.minimum(early_evidence, late_evidence), 0)
        agreement = np.exp(-np.abs(early_evidence - late_evidence) / 0.045)
        support = np.tanh(zero_mean(common) / 0.018) * agreement
        # Move the same support values inside every coarse cell for the control.
        if displaced:
            support = np.roll(cells(support), (5, 7), axis=(1, 3)).reshape(support.shape)
        direction_and_budget = expand(self.direction * self.detail_budget)
        return zero_mean(support[..., None] * direction_and_budget)

    def matched_outputs(self, prediction):
        calibrated = prediction + self.mean_update(prediction, calibrated=True)
        return {
            "original": prediction,
            "uncalibrated_mean": prediction + self.mean_update(prediction, calibrated=False),
            "calibrated_mean": calibrated,
            "dual_anchor_detail": calibrated + self.detail_update(prediction),
            "displaced_detail": calibrated + self.detail_update(prediction, displaced=True),
        }

    def interpolate(self, prediction, strength=1.0):
        """Update the current denoiser clean estimate, preserving the detail constraint."""
        return prediction + strength * (self.mean_update(prediction, calibrated=True) + self.detail_update(prediction))
