"""Observation-supported graph decoding with a per-cell amplitude budget."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from sa_stf_observed_change import ObservationDecoder, ObservedChangeFramework
from sa_stf_training_framework import CELL, down, up


ARMS = ("cross_cell", "within_cell")
MIN_SUPPORT = 0.125


def propagate(fields, guide, edge_logits, cross_cells):
    """Symmetric flux between fine neighbors with zero flux at the patch border."""
    horizontal_gradient = (guide[..., 1:] - guide[..., :-1]).abs().mean(dim=1, keepdim=True)
    vertical_gradient = (guide[..., 1:, :] - guide[..., :-1, :]).abs().mean(dim=1, keepdim=True)
    horizontal = edge_logits[:, :1, :, :-1].sigmoid() * torch.exp(-horizontal_gradient / 0.10)
    vertical = edge_logits[:, 1:, :-1, :].sigmoid() * torch.exp(-vertical_gradient / 0.10)
    if not cross_cells:
        cols = torch.arange(1, fields.shape[-1], device=fields.device)
        rows = torch.arange(1, fields.shape[-2], device=fields.device)
        horizontal = horizontal * (cols % CELL != 0)
        vertical = vertical * (rows % CELL != 0)[:, None]
    for _ in range(2):
        right = horizontal * (fields[..., 1:] - fields[..., :-1])
        below = vertical * (fields[..., 1:, :] - fields[..., :-1, :])
        flux = (F.pad(right, (0, 1, 0, 0)) - F.pad(right, (1, 0, 0, 0))
                + F.pad(below, (0, 0, 0, 1)) - F.pad(below, (0, 0, 1, 0)))
        fields = fields + 0.20 * flux
    return fields


def projected_correction(amplitude, detail, support, evidence):
    """Restrict fine updates while accounting for unspent coarse amplitude."""
    occupancy = down(support)
    feasible = occupancy.clamp_min(MIN_SUPPORT)
    # A sparse allocation caps the total applied amplitude, rather than amplifying single pixels.
    allocated = up(amplitude / feasible) * support
    denominator = torch.where(occupancy > 0, occupancy, torch.ones_like(occupancy))
    centered = detail - up(down(support * detail) / denominator)
    contrast = support * centered * up(evidence)
    return allocated + contrast, amplitude * (occupancy / feasible)


class SupportedBoundaryDecoder(ObservationDecoder):
    def __init__(self, *, cross_cells):
        super().__init__()
        self.cross_cells = cross_cells
        self.structure[-1] = nn.Conv2d(32, 9, 1)
        nn.init.zeros_(self.structure[-1].weight)
        nn.init.zeros_(self.structure[-1].bias)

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
        fine = torch.cat((displacement, early - anchor, late - anchor, up(observed)), dim=1)
        fields, edge_logits = self.structure(fine).float().split((7, 2), dim=1)
        fields = propagate(fields, anchor, edge_logits, self.cross_cells)
        support, detail = fields.split((1, 6), dim=1)
        return projected_correction(amplitude, 0.10 * detail.tanh(), F.hardsigmoid(support), evidence)


class SupportedBoundaryFramework(ObservedChangeFramework):
    """Share the v4.1 change path, losses and DDIM, replacing its decoder."""

    def __init__(self, arm, device, epochs, seed, *, training, external=None):
        if arm not in ARMS or external is not None:
            raise ValueError("The two new structural arms train from random initialization")
        super().__init__("observed_change", device, epochs, seed, training=training)
        self.arm = arm
        self.observation_decoder = SupportedBoundaryDecoder(cross_cells=arm == "cross_cell").to(device)
