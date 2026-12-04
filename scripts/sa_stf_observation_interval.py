"""Observation intervals for the frozen SA-STF within-cell decoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from sa_stf_portable_initialization import portable_author_initialization
from sa_stf_supported_boundary import SupportedBoundaryDecoder, SupportedBoundaryFramework, propagate, projected_correction
from sa_stf_training_framework import down, up


def constrain_amplitude(amplitude, mean, center, half_width):
    distance = mean.clamp(center - half_width, center + half_width) - mean
    zero = torch.zeros_like(distance)
    return amplitude.clamp(torch.minimum(distance, zero), torch.maximum(distance, zero))


class ObservationInterval(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.scale_min = settings["scale_min"]
        self.scale_max = settings["scale_max"]
        self.initial_scale_logit = math.log(
            (settings["scale_initial"] - self.scale_min) / (self.scale_max - settings["scale_initial"])
        )
        self.bias_limit = settings["bias_limit"]
        self.head = nn.Sequential(
            nn.Conv2d(33, 48, 3, padding=1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.SiLU(), nn.Conv2d(48, 18, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, obs):
        # All interval and loss parameters are specified in reflectance units.
        c0, c1, c3, f0, f3 = (down(obs[key].float()) * 0.5 + 0.5 for key in ("c0", "c1", "c3", "f0", "f3"))
        gaps = obs["gaps"].float()
        fraction = gaps[:, :1] / gaps.sum(dim=1, keepdim=True)
        context = torch.cat((fraction, gaps.log1p() / math.log(366)), dim=1)
        context = context[..., None, None].expand(-1, -1, *c1.shape[-2:])
        early_bias, late_bias = f0 - c0, f3 - c3
        corrected = c1 + torch.lerp(early_bias, late_bias, fraction[..., None, None])
        features = torch.cat((c1, corrected, early_bias, late_bias, (f3 - f0).abs(), context), dim=1)
        mixing, offset, scale_logit = self.head(features).float().chunk(3, dim=1)
        center = torch.lerp(c1, corrected, mixing.sigmoid()) + self.bias_limit * offset.tanh()
        scale = self.scale_min + (self.scale_max - self.scale_min) * (scale_logit + self.initial_scale_logit).sigmoid()
        return center, scale


class IntervalDecoder(SupportedBoundaryDecoder):
    def __init__(self, settings, mode):
        super().__init__(cross_cells=False)
        self.interval = ObservationInterval(settings)
        self.mode = mode

    def half_width(self, scale):
        width = math.log(10) * scale
        if self.mode == "tile_mean":
            return width.mean(dim=(-2, -1), keepdim=True).expand_as(width)
        return width

    def correction(self, prediction, obs):
        fraction = (obs["gaps"][:, :1] / obs["gaps"].sum(dim=1, keepdim=True))[..., None, None]
        early, late = obs["f0"], obs["f3"]
        anchor = torch.lerp(early, late, fraction)
        observed = down(obs["c1"] - torch.lerp(obs["c0"], obs["c3"], fraction))
        energy = observed.square().mean(dim=1, keepdim=True)
        evidence = energy / (energy + 0.05**2)
        displacement = prediction - anchor
        coarse = torch.cat((observed, down(displacement), down(anchor), down((early - late).abs())), dim=1)
        amplitude = 0.20 * self.magnitude(coarse).float().tanh() * evidence
        if self.mode != "off":
            center, scale = self.interval(obs)
            amplitude = 2 * constrain_amplitude(
                amplitude * 0.5, down(prediction.float()) * 0.5 + 0.5, center, self.half_width(scale),
            )
        fine = torch.cat((displacement, early - anchor, late - anchor, up(observed)), dim=1)
        fields, edge_logits = self.structure(fine).float().split((7, 2), dim=1)
        support, detail = propagate(fields, anchor, edge_logits, cross_cells=False).split((1, 6), dim=1)
        return projected_correction(amplitude, 0.10 * detail.tanh(), F.hardsigmoid(support), evidence)


class IntervalFramework(SupportedBoundaryFramework):
    def __init__(self, arm, device, epochs, seed, *, training, settings, mode):
        with portable_author_initialization(seed):
            super().__init__("within_cell", device, epochs, seed, training=training)
        self.arm = arm
        self.settings = settings
        # Extend the previously registered decoder without changing its initial weights.
        decoder = self.observation_decoder
        new_decoder = IntervalDecoder(settings, mode).to(device)
        new_decoder.magnitude.load_state_dict(decoder.magnitude.state_dict())
        new_decoder.structure.load_state_dict(decoder.structure.state_dict())
        self.observation_decoder = new_decoder

    def training_loss(self, obs, target, t, noise, epoch):
        total, base, cross = super().training_loss(obs, target, t, noise, epoch)
        center, scale = self.observation_decoder.interval(obs)
        truth = down(target.float()) * 0.5 + 0.5
        center_loss = (truth - center).abs().mean()
        scale_loss = ((truth - center.detach()).abs() / scale + (scale / self.settings["scale_initial"]).log()).mean()
        total = total + self.settings["center_loss_weight"] * center_loss + self.settings["scale_loss_weight"] * scale_loss
        return total, base, cross
