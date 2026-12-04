"""Verify the graph, shared initial conditions, and actual full-resolution learning."""

from pathlib import Path
import time

import torch

from check_sa_stf_observed_change import (
    optimization_step, optimizer_for, prediction_signature, shared_signature, training_tile, weights_signature,
)
import run_sa_stf_training_benchmark as benchmark
from sa_stf_supported_boundary import SupportedBoundaryFramework, projected_correction, propagate
from sa_stf_training_framework import CELL, down


def check_graph(device):
    impulse = torch.zeros((1, 1, 2 * CELL, 2 * CELL), device=device)
    impulse[..., CELL // 2, CELL - 1] = 1
    edges = impulse.new_zeros((1, 2, 2 * CELL, 2 * CELL))
    cross = propagate(impulse, torch.zeros_like(impulse), edges, True)
    local = propagate(impulse, torch.zeros_like(impulse), edges, False)
    if cross[..., CELL:].sum().item() <= 0 or local[..., CELL:].count_nonzero().item():
        raise ValueError("The paired graph treatments did not isolate coarse-cell adjacency")
    torch.testing.assert_close(cross.sum(), impulse.sum())
    torch.testing.assert_close(local.sum(), impulse.sum())
    sparse = impulse * 0.75
    coarse = down(sparse)
    correction, used = projected_correction(torch.ones_like(coarse), impulse, sparse, torch.ones_like(coarse))
    if (used >= 1).any() or correction[sparse == 0].count_nonzero().item():
        raise ValueError("Unsupported locations received a correction")
    torch.testing.assert_close(down(correction.double()), used.double(), atol=1e-7, rtol=0)
    return float(cross[..., CELL:].sum())


def run_preflight(out: Path, cfg, arm, native_preflight, paired=None):
    benchmark.cuda_settings()
    started = time.perf_counter()
    key, obs, truth = training_tile()
    draw = benchmark.stable_seed(f"{cfg['seed']}/0/{key}", 0, f"{benchmark.NOISE_NAMESPACE}_train")
    generator = torch.Generator(device="cuda").manual_seed(draw)
    t = torch.randint(0, 100, (1,), device="cuda", generator=generator)
    noise = torch.randn(truth.shape, device="cuda", generator=generator)
    model = SupportedBoundaryFramework(arm, "cuda", cfg["author_schedule_epochs"],
                                      cfg["seed"], training=True).train()
    model.sampler.loss_pre.eval()
    native = shared_signature(model)
    initial = weights_signature(model.state_dict())
    if native != native_preflight["initial_shared_weights_sha256"] or key != native_preflight["tile"]:
        raise ValueError("The graph arm does not share the v4.1 original-model initialization")
    if paired is not None and initial != paired["full_initial_weights_sha256"]:
        raise ValueError("The two graph models do not share exact initial weights")
    with torch.no_grad():
        zero = model.estimate(model.q_state(truth, obs["c1"], t, noise), t, obs)[0]
        if prediction_signature(zero) != native_preflight["initial_prediction_sha256"]:
            raise ValueError("Zero initialized graph arm changed the original prediction")
    graph_flux = check_graph(zero.device)
    torch.cuda.reset_peak_memory_stats()
    optimizer = optimizer_for(model, cfg)
    first, _, _ = optimization_step(model, optimizer, cfg, obs, truth, t, noise)
    second, _, _ = optimization_step(model, optimizer, cfg, obs, truth, t, noise)
    head = model.observation_decoder.structure[-1].weight.grad
    gradients = {"support_and_detail": float(head[:7].abs().sum()), "edges": float(head[7:].abs().sum())}
    if min(gradients.values()) <= 0:
        raise ValueError(f"A graph component has no training gradient: {gradients}")
    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    del optimizer
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    model.eval()
    with torch.inference_mode():
        residual, allowance = model.observation_decoder.correction(zero, obs)
        mean_error = float((down(residual.double()) - allowance.double()).abs().max())
        if mean_error > 1e-6:
            raise ValueError(f"The applied amplitude and grid mean differ: {mean_error}")
        gaps = obs["gaps"]
        weight = (gaps[:, :1] / gaps.sum(dim=1, keepdim=True))[..., None, None]
        neutral = dict(obs, c1=torch.lerp(obs["c0"], obs["c3"], weight))
        delta, _ = model.observation_decoder.correction(zero, neutral)
        if delta.count_nonzero().item():
            raise ValueError("A neutral coarse observation received an update")
        calls = []
        cache = benchmark.StaticConditionCache(model.sampler.model_x0)
        cache.enabled = True
        with model.sampler.model_x0.register_forward_hook(lambda *_: calls.append(1)):
            generated = model.sample(obs, draw)
        cache.clear()
        if len(calls) != cfg["sampling_steps"] or not torch.isfinite(generated).all():
            raise ValueError("The graph arm did not generate a finite 50-step prediction")
        try:
            model.sample(dict(obs, f1=truth), draw)
        except ValueError as error:
            if "target fine image" not in str(error):
                raise
        else:
            raise ValueError("Target fine input entered sampling")
    snapshot = {
        "arm": arm, "tile": key, "full_initial_weights_sha256": initial,
        "original_initial_weights_sha256": native, "original_step_zero_identical": True,
        "synthetic_cross_cell_flux": graph_flux, "checkpoint_format": list(model.denoiser_weights()),
        "two_step_loss": [first, second], "head_gradient_l1": gradients, "peak_mib": peak_mib,
        "coarse_mean_max_abs_error": mean_error, "neutral_correction_zero": True,
        "nfe": len(calls), "target_fine_rejected": True, "seconds": time.perf_counter() - started,
    }
    benchmark.write_json(out / f"PREFLIGHT_{arm}.json", snapshot)
    return snapshot
