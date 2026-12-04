"""Trainable observation and diffusion alternatives for the unchanged SA-STF UNet."""

from __future__ import annotations

import ast
import importlib.util
import types
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from sa_stf_counterfactual import CELL, down, up, vgg_loss


WORK = Path(__file__).resolve().parents[1]
AUTHOR = WORK / "repos/SA-STF"


def load_author_modules():
    """Load the model equations without the author's separate GDAL entry point."""
    folder = AUTHOR / "Diffusion"
    spec = importlib.util.spec_from_file_location("sa_stf_full_unet", folder / "Model.py")
    architecture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(architecture)
    source = folder / "diffusion_res.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.ImportFrom) and node.module == "Diffusion.loss_perceptual")]
    sampler = types.ModuleType("sa_stf_full_diffusion")
    sampler.PerceptualLoss = None
    exec(compile(tree, str(source), "exec"), sampler.__dict__)
    return architecture.UNet, sampler


UNet, diffusion_res = load_author_modules()


# The last control has the same architecture, data, and noise schedule as the full model.
# It omits both explicit training signals for the fitted observation and routing functions.
ARMS = {
    "native": (False, False, False, False),
    "calibration": (True, False, False, True),
    "split_diffusion": (False, True, False, True),
    "innovation_route": (False, False, True, True),
    "calibration_split": (True, True, False, True),
    "full": (True, True, True, True),
    "full_no_aux": (True, True, True, False),
}
NOISE_NAMESPACE = "sa_stf_whole_benchmark_v1"


def root_mean_square(x, dim=1):
    return (x.square().mean(dim=dim, keepdim=True) + 1e-8).sqrt()


def split(x):
    coarse = down(x)
    return coarse, x - up(coarse)


def neighbors(x):
    channels = x.shape[1]
    padded = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return F.unfold(padded, 3).reshape(x.shape[0], channels, 9, *x.shape[-2:])


class ObservationModel(nn.Module):
    """Estimate an effective spatial/spectral operator from an available anchor."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(24, 32, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(32, 21, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        center = torch.zeros(1, 9, 1, 1)
        center[:, 4] = 1
        self.register_buffer("center", center)

    def from_anchor(self, fine, coarse):
        f, c = down(fine), down(coarse)
        local_texture = (down(fine.square()) - f.square()).clamp_min(1e-8).sqrt()
        pred = self.net(torch.cat((f, c, c - f, local_texture), dim=1)).float()
        logits, gain, bias = pred.split((9, 6, 6), dim=1)
        kernel = 0.7 * self.center + 0.3 * logits.softmax(dim=1)
        return kernel, 1 + 0.25 * gain.tanh(), 0.12 * bias.tanh()

    @staticmethod
    def spatial(x, kernel):
        return (neighbors(x) * kernel[:, None]).sum(dim=2)

    def transfer(self, fine, operator):
        kernel, gain, bias = operator
        return gain * self.spatial(down(fine), kernel) + bias

    def forward(self, obs, weight):
        f0, f3, c0, c3 = (obs[k] for k in ("f0", "f3", "c0", "c3"))
        early, late = self.from_anchor(f0, c0), self.from_anchor(f3, c3)
        c0_mean, c3_mean = down(c0), down(c3)
        error_late = self.transfer(f3, early) - c3_mean
        error_early = self.transfer(f0, late) - c0_mean
        kernel, gain, _ = (torch.lerp(a, b, weight) for a, b in zip(early, late))
        confidence = (-torch.lerp(root_mean_square(error_late),
                                  root_mean_square(error_early), weight) / 0.12).exp()
        sensor_change = (down(obs["c1"]) - torch.lerp(c0_mean, c3_mean, weight)) / gain
        # A strictly dominant center coefficient gives a bounded inverse iteration.
        recovered = sensor_change
        for _ in range(2):
            recovered = recovered + 0.8 * (sensor_change - self.spatial(recovered, kernel))
        plausible_change = torch.lerp(sensor_change, recovered, confidence).clamp(-0.45, 0.45)
        lattice = torch.lerp(down(f0), down(f3), weight) + plausible_change
        cross_loss = 0.5 * (
            F.smooth_l1_loss(error_early, torch.zeros_like(error_early), beta=0.04)
            + F.smooth_l1_loss(error_late, torch.zeros_like(error_late), beta=0.04)
        )
        return lattice.clamp(-1, 1), cross_loss


class ChangeRouting(nn.Module):
    """Replace the deepest hard choice between anchors with a learned third path."""

    def __init__(self, fusion):
        super().__init__()
        self.original = fusion
        width = fusion.res_conv.in_channels
        self.innovation = nn.Sequential(nn.Conv2d(width * 3, width // 4, 1), nn.SiLU(),
                                        nn.Conv2d(width // 4, width // 4, 3, padding=1),
                                        nn.SiLU(), nn.Conv2d(width // 4, width, 1))
        self.routing = nn.Sequential(nn.Conv2d(6, 24, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(24, 3, 1))
        nn.init.zeros_(self.routing[-1].weight)
        nn.init.zeros_(self.routing[-1].bias)
        self.logits = None

    def forward(self, lrsr, refsr0, ref0, refsr1, ref1):
        block = self.original
        lrsr, refsr0, ref0, refsr1, ref1 = (
            block.attention(x) for x in (lrsr, refsr0, ref0, refsr1, ref1)
        )
        before, lr0 = block.time_attention0(lr=lrsr, reflr0=refsr0, ref0=ref0)
        after, lr1 = block.time_attention1(lr=lrsr, reflr0=refsr1, ref0=ref1)
        base = (before + after) * 0.5
        change = lrsr - (refsr0 + refsr1) * 0.5
        new = base + self.innovation(torch.cat((lrsr, base, change), dim=1))
        evidence = (lrsr - refsr0, lrsr - refsr1, ref0 - ref1,
                    lrsr - before, lrsr - after, change)
        self.logits = self.routing(torch.cat([root_mean_square(x.float()) for x in evidence], dim=1))
        w0, w1, wn = self.logits.float().softmax(dim=1).split(1, dim=1)
        fused = (w0 * before.float() + w1 * after.float() + wn * new.float()).to(lrsr.dtype)
        return block.final_conv(fused) + block.res_conv(lrsr), lrsr, lr0, lr1


def route_loss(logits, truth, obs):
    with torch.no_grad():
        e0 = down((truth - obs["f0"]).square()).mean(dim=1, keepdim=True).sqrt()
        e3 = down((truth - obs["f3"]).square()).mean(dim=1, keepdim=True).sqrt()
        coarse_change = torch.minimum(root_mean_square(down(obs["c1"] - obs["c0"])),
                                      root_mean_square(down(obs["c1"] - obs["c3"])))
        inferred_new = (torch.minimum(e0, e3) > 0.085) & (coarse_change > 0.042)
        target_anchor = torch.cat((-e0, -e3), dim=1).div(0.03).softmax(dim=1)
        target = torch.cat((target_anchor * (~inferred_new), inferred_new.float()), dim=1)
    weights = 1 + 2 * inferred_new
    cross_entropy = -(target * logits.float().log_softmax(dim=1)).sum(dim=1, keepdim=True)
    return (weights * cross_entropy).sum() / weights.sum()


def checkpoint_layers(network, criterion):
    """Recompute memory-heavy blocks during backpropagation at full tile size."""
    def wrap(module):
        original = module.forward

        def recompute(*args):
            return checkpoint(original, *args, use_reentrant=False)

        module.forward = recompute

    for group in (network.image_downs, network.image_fusion, network.noise_downs,
                  network.image_ups):
        for layer in group:
            if len(list(layer.children())):
                wrap(layer)
    wrap(criterion)


class TrainingFramework(nn.Module):
    """Hold one arm's trainable model and its mutually consistent diffusion equations."""

    def __init__(self, arm, device, epochs, seed, *, training, external=None):
        super().__init__()
        calibrated, dual, routed, auxiliary = ARMS[arm]
        self.dual, self.auxiliary = dual, auxiliary
        torch.manual_seed(seed)
        core = UNet(in_channel=6, out_channel=6, inner_channel=64, norm_groups=32,
                    channel_mults=(1, 2, 4, 8, 8), dropout=0)
        if external is not None:
            core.load_state_dict(torch.load(external, map_location="cpu", weights_only=True), strict=True)
        if routed:
            deepest = core.image_fusion[-1]
            deepest.fusion = ChangeRouting(deepest.fusion)
        self.calibration = ObservationModel() if calibrated else None
        criterion = vgg_loss(WORK / "checkpoints/external/vgg16_bn-6c64b313.pth", device) if training else None
        with patch.object(diffusion_res, "PerceptualLoss", return_value=criterion):
            self.sampler = diffusion_res.ResidualDiffusion(
                core, total_epoch=epochs, timesteps=100, sampling_steps=50,
                ddim_sampling_eta=0.0, device=device,
            )
        if training:
            checkpoint_layers(core, criterion)
        angle = torch.linspace(0, torch.pi / 2, 100)
        detail_signal = angle.cos().clamp(0, 1)
        detail_signal[-1] = 0.0
        signal = torch.stack((detail_signal.square(), detail_signal), dim=1)
        self.register_buffer("signal", signal)
        self.register_buffer("noise_level", (1 - signal.square()).sqrt())
        self.to(device)

    def denoiser_weights(self):
        weights = {"denoiser": self.sampler.model_x0.state_dict()}
        if self.calibration is not None:
            weights["calibration"] = self.calibration.state_dict()
        return weights

    def load_denoiser_weights(self, weights):
        self.sampler.model_x0.load_state_dict(weights["denoiser"], strict=True)
        if self.calibration is not None:
            self.calibration.load_state_dict(weights["calibration"], strict=True)

    def parameters_to_train(self):
        return [p for p in self.parameters() if p.requires_grad]

    def origin(self, obs):
        c = obs["c1"]
        if self.calibration is None and not self.dual:
            return c, c.new_zeros(())
        gaps = obs["gaps"]
        weight = (gaps[:, 0] / gaps.sum(dim=1)).view(-1, 1, 1, 1)
        coarse, loss = (self.calibration(obs, weight) if self.calibration is not None
                        else (down(c), c.new_zeros(())))
        anchor = torch.lerp(obs["f0"], obs["f3"], weight) if self.dual else c
        return up(coarse) + split(anchor)[1], loss

    def estimate(self, state, t, obs):
        observations = (obs["c1"], obs["c0"], obs["f0"], obs["c3"], obs["f3"])
        if not self.dual:
            return self.sampler.get_x0_predict(state, t, observations[0], observations[2],
                                               observations[1], observations[4], observations[3])
        times = ((1 - self.signal[t, 0:1]) * self.sampler.timesteps,
                 self.noise_level[t, 1:2] * self.sampler.timesteps)
        return self.sampler.model_x0(state, times, *observations)

    def q_state(self, target, center, t, noise):
        if not self.dual:
            return self.sampler.q_sample(target, center - target, t, noise)
        yc, yd = split(target - center)
        nc, nd = split(noise)
        a, b = self.signal[t], self.noise_level[t]
        return (center + up(a[:, 0, None, None, None] * yc + 0.16 * CELL * b[:, 0, None, None, None] * nc)
                + a[:, 1, None, None, None] * yd + b[:, 1, None, None, None] * nd)

    def training_loss(self, obs, target, t, noise, epoch):
        center, cross_loss = self.origin(obs)
        state = self.q_state(target, center, t, noise)
        outputs = self.estimate(state, t, obs)
        pred, features, early, late = (part.float() for part in outputs)
        base, _ = self.sampler.get_loss(target, pred, features, early, late, epoch, 1e-4)
        total = base
        if self.dual:
            coarse, detail = split(pred - target)
            total = total + 0.25 * coarse.abs().mean() + 0.10 * detail.abs().mean()
        if self.auxiliary:
            total = total + 0.25 * cross_loss
            fusion = self.sampler.model_x0.image_fusion[-1].fusion
            if isinstance(fusion, ChangeRouting):
                total = total + 0.02 * route_loss(fusion.logits, target, obs)
        return total, base.detach(), cross_loss.detach()

    def reverse(self, state, pred, center, i, j):
        if not self.dual:
            assume = self.sampler
            fraction = assume.betas_cumsum[j] / assume.betas_cumsum[i]
            drift = assume.alphas_cumsum[j] - assume.alphas_cumsum[i] * fraction
            return fraction * state + (1 - fraction) * pred + drift * (center - pred)
        a, b = self.signal, self.noise_level
        ratio = b[j] / b[i].clamp_min(1e-7)
        magnitude = a[j] - ratio * a[i]
        xc, xd = split(state - center)
        yc, yd = split(pred - center)
        return center + up(ratio[0] * xc + magnitude[0] * yc) + ratio[1] * xd + magnitude[1] * yd

    def sample(self, obs, seed):
        if "f1" in obs:
            raise ValueError("The target fine image cannot enter generation")
        center, _ = self.origin(obs)
        rng = torch.Generator(device=center.device).manual_seed(seed)
        noise = torch.randn(center.shape, device=center.device, generator=rng)
        if self.dual:
            low, high = split(noise)
            state = center + 0.16 * CELL * up(low) + high
        else:
            state = center + noise
        times = list(reversed(torch.linspace(-1, 99, 51).int().tolist()))
        for i, j in zip(times[:-1], times[1:]):
            time = torch.full((center.shape[0],), i, device=center.device, dtype=torch.long)
            pred = self.estimate(state, time, obs)[0].float()
            if j < 0:
                return pred
            state = self.reverse(state, pred, center, i, j)
        raise RuntimeError("The sampling schedule did not reach its terminal output")
