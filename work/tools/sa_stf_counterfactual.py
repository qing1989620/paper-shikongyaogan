"""Train observable temporal change and subpixel uncertainty separately in SA-STF."""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F

CELL = 16
INPUTS = ("f0", "f3", "c0", "c1", "c3")
ARMS = ("native_real", "native_same_data", "capacity", "factorized", "counterfactual")
MIN_SCALE = 0.006
MAX_SCALE = 0.096


def down(x):
    return F.avg_pool2d(x, CELL)


def up(x):
    return x.repeat_interleave(CELL, -2).repeat_interleave(CELL, -1)


def detail(x):
    return x - up(down(x))


def cells(x):
    batch, channels, h, w = x.shape
    return x.reshape(batch, channels, h // CELL, CELL, w // CELL, CELL)


def scale_target(x):
    return x.clamp(MIN_SCALE, MAX_SCALE).log()


def vgg_loss(checkpoint, device):
    """Use the original perceptual loss with the exact published VGG feature weights."""
    from torchvision.models.vgg import cfgs, make_layers

    source = Path(__file__).resolve().parents[1] / "repos/SA-STF/Diffusion/loss_perceptual.py"
    spec = importlib.util.spec_from_file_location("author_perceptual", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    features = make_layers(cfgs["D"], batch_norm=True)
    features.load_state_dict({k.removeprefix("features."): v for k, v in ck.items() if k.startswith("features.")},
                             strict=True)
    with patch.object(mod.models, "vgg16_bn", return_value=types.SimpleNamespace(features=features)):
        return mod.PerceptualLoss([0, 1, 2], [1.0, 0.8, 0.6], device)


class ChangeDenoiser(nn.Module):
    """Augment each clean-image estimate using shared decoder features."""

    def __init__(self, core, arm):
        super().__init__()
        self.core = core
        self.split = arm != "capacity"
        self.stem = nn.Sequential(
            nn.Conv2d(94, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
        )
        self.amplitude = nn.Conv2d(48, 6, 1)
        self.location = nn.Conv2d(48, 6, 1)
        self.uncertainty = nn.Conv2d(48, 1, 1)
        for head in (self.amplitude, self.location, self.uncertainty):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        nn.init.constant_(self.uncertainty.bias, -1.5)
        self._hidden = None
        self.scale = None
        self.core.final_conv.register_forward_pre_hook(self._capture)

    def _capture(self, _module, args):
        self._hidden = args[0]

    def forward(self, xt, time, lrsr, refsr0, ref0, refsr1, ref1):
        prediction, *original_aux = self.core(xt, time, lrsr, refsr0, ref0, refsr1, ref1)
        hidden, self._hidden = self._hidden, None
        context = torch.cat((hidden, lrsr - refsr0, lrsr - refsr1, ref0 - ref1, ref0, ref1), dim=1)
        features = self.stem(context)
        scale = MIN_SCALE + (MAX_SCALE - MIN_SCALE) * self.uncertainty(features).float().sigmoid()
        self.scale = scale
        amplitude = self.amplitude(features).float()
        high = self.location(features).float() * (0.035 / (0.035 + scale))
        if self.split:
            amplitude = up(down(amplitude))
            high = detail(high)
        return (prediction.float() + 0.1 * (amplitude + high), *original_aux)


def coarse_observations(obs, target):
    return {"f0": obs["f0"], "f3": obs["f3"],
            "c0": up(down(obs["f0"])), "c1": up(down(target)), "c3": up(down(obs["f3"]))}


def bounded_add(base, delta):
    safe = torch.where(delta > 0, (1 - base) / delta.clamp_min(1e-8),
                       (-1 - base) / delta.clamp_max(-1e-8))
    factor = torch.where(delta.abs() > 1e-8, safe, torch.ones_like(delta))
    weight = cells(factor).amin(dim=(1, 3, 5), keepdim=True).clamp(0, 1)
    return base + (cells(delta) * weight).reshape_as(base) * 0.98


def intervention(obs, target, kind, location):
    """Build a pair under a known box sensor, using only an actual training tile."""
    row, col, dy, dx = location
    fine_h, fine_w = target.shape[-2:]
    if not 0 <= row < fine_h // CELL - 1 or not 0 <= col < fine_w // CELL - 1:
        raise ValueError("Counterfactual footprint leaves the tile")
    cover = target.new_zeros((target.shape[0], 1, fine_h // CELL, fine_w // CELL))
    cover[..., row:row+2, col:col+2] = 1
    if kind == "equivalent":
        change = detail(target - (obs["f0"] + obs["f3"]) * 0.5)
        shifted = torch.roll(cells(change), (dy, dx), dims=(3, 5)).reshape_as(change)
        neighbor = bounded_add(target, 0.72 * up(cover) * (shifted - change))
    elif kind == "observed":
        pooled = down(target)
        vector = pooled[..., row:row+1, col:col+1] - pooled[..., -1:, -1:]
        water_like = target.new_tensor([-0.02, -0.025, -0.03, -0.13, -0.16, -0.13]).view(1, 6, 1, 1)
        contrast = vector.square().mean(dim=1, keepdim=True).sqrt()
        directional = torch.where(contrast < 0.012, water_like, 0.14 * vector / contrast.clamp_min(0.10))
        neighbor = bounded_add(target, up(cover * directional))
        if down(neighbor - target).abs().max() < 1e-5:
            # Saturation may annul a shared spectral move. Select safe bandwise moves.
            blocks = cells(target)
            brighter = (1 - blocks.amax(dim=(3, 5))).clamp(0, 0.14)
            darker = (1 + blocks.amin(dim=(3, 5))).clamp(0, 0.14)
            safe_delta = torch.where(brighter >= darker, brighter, -darker)
            neighbor = target + 0.98 * up(cover * safe_delta)
            if down(neighbor - target).abs().max() < 1e-5:
                # When an entire cell spans both bounds, use a bounded convex change.
                interior = torch.where(pooled >= 0, -0.25, 0.25)
                neighbor = target + 0.12 * up(cover) * (up(interior) - target)
    else:
        raise ValueError(f"Unknown counterfactual type {kind}")
    original = coarse_observations(obs, target)
    counterpart = coarse_observations(obs, neighbor)
    maximum = (original["c1"] - counterpart["c1"]).abs().max()
    if kind == "equivalent":
        if maximum > 2e-6:
            raise ValueError("Observation-equivalent targets have different coarse means")
        counterpart = original
    elif maximum < 1e-5:
        raise ValueError("The observable intervention produced no coarse signal")
    return original, counterpart, neighbor, cover


def original_loss(sampler, output, truth):
    estimate, encoded, first, last = (x.float() for x in output)
    return sampler.get_loss(truth, estimate, encoded, first, last, sampler.warm_epoch, 1e-4)[0]


def train_loss(sampler, output, truth, arm, scale, scale_oracle=None):
    value = original_loss(sampler, output, truth)
    residual = output[0].float() - truth
    if arm in ("factorized", "counterfactual"):
        value = value + 0.18 * (down(residual).abs().mean() + 0.7 * detail(residual).abs().mean())
    if scale is not None:
        if scale_oracle is None:
            scale_oracle = detail(residual.detach()).abs().mean(dim=1, keepdim=True) + MIN_SCALE
            weight = 0.002
        else:
            weight = 0.008
        value = value + weight * F.smooth_l1_loss(scale.log(), scale_target(scale_oracle))
    return value


def pair_spread(first, second):
    difference = detail(first - second)
    return (0.25 * difference.square().mean(dim=1, keepdim=True) + MIN_SCALE**2).sqrt()


def measured_response(first, second, truth, alternative, cover):
    estimate = down(second - first)
    observation = down(alternative - truth)
    difference = (estimate - observation).abs()
    return (difference * (0.15 + cover)).sum() / ((0.15 + cover).sum() * estimate.shape[1])
