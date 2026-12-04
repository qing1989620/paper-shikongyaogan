"""Observation-driven deep fusion and coarse-conserving decoding for SA-STF."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from sa_stf_terminal_event import event_supervision
from sa_stf_training_framework import TrainingFramework, down, root_mean_square, up


ARMS = ("native", "observed_change", "native_event")


class TargetDateFusion(nn.Module):
    """Let evidence from both coarse anchors activate a new-structure path."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        width = original.res_conv.in_channels
        self.change = nn.Conv2d(2 * width, 96, 1, bias=False)
        self.texture = nn.Conv2d(width, 96, 1)
        self.proposal = nn.Sequential(
            nn.Conv2d(96, 96, 3, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, width, 1, bias=False),
        )
        self.reliability = nn.Sequential(
            nn.Conv2d(4, 24, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 1, 1),
        )
        nn.init.zeros_(self.proposal[-1].weight)

    def forward(self, lrsr, refsr0, ref0, refsr1, ref1):
        fused, coarse, projection0, projection1 = self.original(lrsr, refsr0, ref0, refsr1, ref1)
        d0, d1 = lrsr - refsr0, lrsr - refsr1
        strength0, strength1 = root_mean_square(d0.float()), root_mean_square(d1.float())
        agreement = F.cosine_similarity(d0.float(), d1.float(), dim=1).unsqueeze(1).clamp_min(0)
        evidence = torch.cat((strength0, strength1, root_mean_square((ref0 - ref1).float()), agreement), dim=1)
        strength = torch.minimum(strength0, strength1)
        weight = agreement * (strength / (strength + 0.25)) * self.reliability(evidence).float().sigmoid()
        signal = self.change(torch.cat((d0, d1), dim=1))
        texture = self.texture((ref0 + ref1) * 0.5).tanh()
        residual = self.proposal(signal * (1 + texture))
        return fused + (weight * residual.float()).to(fused.dtype), coarse, projection0, projection1


class ObservationDecoder(nn.Module):
    """Reconstruct a signed coarse correction with a mean-preserving fine allocation."""

    def __init__(self):
        super().__init__()
        self.magnitude = nn.Sequential(
            nn.Conv2d(24, 48, 3, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 48, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(48, 6, 1),
        )
        self.structure = nn.Sequential(
            nn.Conv2d(24, 32, 3, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 7, 1),
        )
        for module in (self.magnitude[-1], self.structure[-1]):
            nn.init.zeros_(module.weight)
            nn.init.zeros_(module.bias)

    def correction(self, prediction, obs):
        weight = (obs["gaps"][:, :1] / obs["gaps"].sum(dim=1, keepdim=True))[..., None, None]
        f0, f3 = obs["f0"], obs["f3"]
        anchor = torch.lerp(f0, f3, weight)
        observed = down(obs["c1"] - torch.lerp(obs["c0"], obs["c3"], weight))
        energy = observed.square().mean(dim=1, keepdim=True)
        support = energy / (energy + 0.05**2)
        coarse_features = torch.cat((observed, down(prediction - anchor), down(anchor), down((f0 - f3).abs())), dim=1)
        amplitude = 0.20 * self.magnitude(coarse_features).float().tanh() * support
        inputs = torch.cat((prediction - anchor, f0 - anchor, f3 - anchor, up(observed)), dim=1)
        density, detail = self.structure(inputs).float().split((1, 6), dim=1)
        density = 0.5 + 1.5 * density.sigmoid()
        density = density / up(down(density))
        detail = 0.10 * detail.tanh()
        fine_residual = (detail - up(down(detail))) * up(support)
        return up(amplitude) * density + fine_residual, amplitude

    def forward(self, prediction, obs):
        correction, _ = self.correction(prediction, obs)
        return prediction + correction


class ObservedChangeFramework(TrainingFramework):
    """Use the author's diffusion schedule and replace how change reaches the estimate."""

    def __init__(self, arm, device, epochs, seed, *, training, external=None):
        if arm not in ARMS or external is not None:
            raise ValueError("This benchmark trains the source architecture from scratch")
        super().__init__("native", device, epochs, seed, training=training)
        self.arm = arm
        self.observation_decoder = None
        if arm == "observed_change":
            deepest = self.sampler.model_x0.image_fusion[-1]
            deepest.fusion = TargetDateFusion(deepest.fusion).to(device)
            self.observation_decoder = ObservationDecoder().to(device)

    def estimate(self, state, t, obs):
        prediction, *alignment = super().estimate(state, t, obs)
        if self.observation_decoder is not None:
            prediction = prediction.float()
            if self.training and torch.is_grad_enabled():
                prediction = checkpoint(self.observation_decoder, prediction, obs, use_reentrant=False)
            else:
                prediction = self.observation_decoder(prediction, obs)
        return prediction, *alignment

    def reverse(self, state, pred, center, i, j):
        # Match the on-device square root used by the author's eta=0 DDIM.
        sampler = self.sampler
        fraction = sampler.betas2_cumsum[j].sqrt() / sampler.betas_cumsum[i]
        drift = sampler.alphas_cumsum[j] - sampler.alphas_cumsum[i] * fraction
        return fraction * state + (1 - fraction) * pred + drift * (center - pred)

    def training_loss(self, obs, target, t, noise, epoch):
        if self.arm == "native":
            return super().training_loss(obs, target, t, noise, epoch)
        center, cross = self.origin(obs)
        noisy = self.q_state(target, center, t, noise)
        pred, features, early, late = (x.float() for x in self.estimate(noisy, t, obs))
        base, _ = self.sampler.get_loss(target, pred, features, early, late, epoch, 1e-4)
        return base + event_supervision(pred, target, obs, signed=False), base.detach(), cross.detach()

    def denoiser_weights(self):
        weights = super().denoiser_weights()
        if self.observation_decoder is not None:
            weights["observation_decoder"] = self.observation_decoder.state_dict()
        return weights

    def load_denoiser_weights(self, weights):
        super().load_denoiser_weights(weights)
        if self.observation_decoder is not None:
            self.observation_decoder.load_state_dict(weights["observation_decoder"], strict=True)
