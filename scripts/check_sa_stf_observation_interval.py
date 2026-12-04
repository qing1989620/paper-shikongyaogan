"""Preflight the actual CUDA/BF16 path and replay representative frozen baseline draws."""

from pathlib import Path
from tempfile import TemporaryDirectory
import time

import torch

import run_sa_stf_training_benchmark as benchmark
from check_sa_stf_observed_change import (
    optimization_step, optimizer_for, prediction_signature, shared_signature, weights_signature,
)
from sa_stf_observation_interval import constrain_amplitude
from sa_stf_observed_change import ObservedChangeFramework
from sa_stf_portable_initialization import portable_author_initialization
from sa_stf_training_framework import down


def reference_tile(key):
    domain, split, stem = key.split("/")
    if domain not in benchmark.DOMAINS or split != "train":
        raise ValueError(f"Unexpected frozen preflight tile: {key}")
    dataset = benchmark.Patches(domain, split)
    index = next((i for i, path in enumerate(dataset.files) if path.stem == stem), None)
    if index is None:
        raise ValueError(f"The frozen preflight tile is missing: {key}")
    sample, _, obs, truth = benchmark.batch(dataset, index)
    if sample["key"] != key:
        raise ValueError(f"The loaded preflight tile key differs from {key}")
    return obs, truth


def check_projection(device):
    mean = torch.tensor([0.5, 0.75, 0.25, 0.75, 0.25], device=device)
    center = torch.full_like(mean, 0.5)
    width = torch.full_like(mean, 0.1)
    amplitude = torch.tensor([0.3, -0.3, 0.3, 0.3, -0.3], device=device)
    expected = torch.tensor([0, -0.15, 0.15, 0, 0], device=device)
    torch.testing.assert_close(constrain_amplitude(amplitude, mean, center, width), expected)


def sampled(model, obs, draw, steps):
    calls = []
    cache = benchmark.StaticConditionCache(model.sampler.model_x0)
    cache.enabled = True
    torch.cuda.synchronize()
    started = time.perf_counter()
    with model.sampler.model_x0.register_forward_hook(lambda *_: calls.append(1)):
        prediction = model.sample(obs, draw)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    cache.clear()
    cache.enabled = False
    if len(calls) != steps or not torch.isfinite(prediction).all():
        raise ValueError(f"Expected {steps} finite denoiser steps, got {len(calls)}")
    return prediction, seconds


def check_arm(out, cfg, arm, factory, reference):
    benchmark.cuda_settings()
    key = reference["tile"]
    obs, truth = reference_tile(key)
    draw = benchmark.stable_seed(f"{cfg['seed']}/0/{key}", 0, f"{benchmark.NOISE_NAMESPACE}_train")
    generator = torch.Generator(device="cuda").manual_seed(draw)
    t = torch.randint(0, 100, (1,), device="cuda", generator=generator)
    noise = torch.randn(truth.shape, device="cuda", generator=generator)
    model = factory(arm, "cuda", cfg["author_schedule_epochs"], cfg["seed"], training=True)
    model.train()
    model.sampler.loss_pre.eval()
    initial = weights_signature(model.state_dict())
    shared = shared_signature(model)
    expected = reference["initial_shared_weights_sha256"]
    if shared != expected:
        raise ValueError(f"SA-STF initialization on {key} has hash {shared}, expected {expected}")
    print(f"Frozen preflight tile {key} and author initialization {shared} verified", flush=True)
    check_projection(truth.device)
    with torch.no_grad():
        state = model.q_state(truth, obs["c1"], t, noise)
        with portable_author_initialization(cfg["seed"]):
            native = ObservedChangeFramework("native", "cuda", cfg["author_schedule_epochs"], cfg["seed"],
                                             training=False).eval()
        zero = model.estimate(state, t, obs)[0]
        torch.testing.assert_close(zero, native.estimate(state, t, obs)[0], rtol=0, atol=0)
        del native
        _, initial_scale = model.observation_decoder.interval(obs)
        torch.testing.assert_close(initial_scale, torch.full_like(initial_scale, cfg["interval"]["scale_initial"]))
    optimizer = optimizer_for(model, cfg)
    torch.cuda.reset_peak_memory_stats()
    first, _, first_seconds = optimization_step(model, optimizer, cfg, obs, truth, t, noise)
    head = model.observation_decoder.interval.head[-1].weight.grad
    gradients = [float(part.abs().sum()) for part in head.chunk(3, dim=0)]
    if not all(value > 0 for value in gradients):
        raise ValueError(f"A coarse calibration component has no gradient: {gradients}")
    with TemporaryDirectory(prefix=f"preflight_{arm}_", dir=out) as directory:
        path = Path(directory) / "resume.pth"
        saved_signature = weights_signature(model.state_dict())
        benchmark.write_checkpoint(path, {"weights": model.denoiser_weights(), "optimizer": optimizer.state_dict(),
                                          "updates": 1, "cursor": 4})
        expected, _, warm_seconds = optimization_step(model, optimizer, cfg, obs, truth, t, noise)
        expected_weights = {name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()
                            if parameter.requires_grad}
        optimizer.state.clear()
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.load_denoiser_weights(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        if (saved["updates"], saved["cursor"]) != (1, 4) or weights_signature(model.state_dict()) != saved_signature:
            raise ValueError("The checkpoint did not restore exact parameters and cursor")
        del saved
        resumed, _, _ = optimization_step(model, optimizer, cfg, obs, truth, t, noise)
        torch.testing.assert_close(resumed, expected, atol=1e-6, rtol=1e-5)
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                torch.testing.assert_close(parameter.detach().cpu(), expected_weights[name], atol=1e-6, rtol=1e-5,
                                           msg=f"Resume update changed {name}")
        del expected_weights
    peak = torch.cuda.max_memory_allocated() / 2**20
    del optimizer
    model.zero_grad(set_to_none=True)
    model.eval()
    with torch.inference_mode():
        decoder = model.observation_decoder
        residual, applied = decoder.correction(zero, obs)
        torch.testing.assert_close(down(residual), applied, rtol=0, atol=2e-6)
        center, scale = decoder.interval(obs)
        mean = down(zero) * 0.5 + 0.5
        width = decoder.half_width(scale)
        step = applied * 0.5
        gap_before = (mean.clamp(center - width, center + width) - mean).abs()
        after = mean + step
        gap_after = (after.clamp(center - width, center + width) - after).abs()
        if not torch.all(gap_after <= gap_before + 1e-7):
            raise ValueError("An allocated coarse correction moved away from its interval")
        try:
            model.sample(dict(obs, f1=truth), draw)
        except ValueError as error:
            if "target fine image" not in str(error):
                raise
        else:
            raise ValueError("The sampling path accepted the target fine image")
        _, sample_seconds = sampled(model, obs, draw, cfg["sampling_steps"])
    return {"tile": key, "full_initial_weights_sha256": initial, "shared_initial_weights_sha256": shared,
            "train_noise_sha256": prediction_signature(noise), "timestep": int(t.item()),
            "initial_prediction_equal": True, "initial_scale": cfg["interval"]["scale_initial"],
            "calibration_gradient_l1_mixing_bias_scale": gradients, "losses": [first, expected, resumed],
            "resume_exact_state_and_close_step": True, "target_fine_rejected": True,
            "projection_mean_max_error": float((down(residual) - applied).abs().max()),
            "train_peak_mib": peak, "first_step_seconds": first_seconds, "warm_step_seconds": warm_seconds,
            "ddim_seconds": sample_seconds, "nfe": cfg["sampling_steps"]}


@torch.inference_mode()
def check_baselines(cfg, factory, reference_noise):
    benchmark.cuda_settings()
    results = []
    for arm, relative in cfg["reference_arms"].items():
        source = benchmark.ROOT / relative
        old = {(row["key"], row["repeat"]): row for row in benchmark.read_csv(source / "val/per_tile.csv")}
        model = factory(arm, "cuda", cfg["author_schedule_epochs"], cfg["seed"], training=False).eval()
        model.load_denoiser_weights(torch.load(source / "checkpoint.pth", map_location="cpu", weights_only=True))
        for domain in benchmark.DOMAINS:
            sample, _, obs, truth = benchmark.batch(benchmark.Patches(domain, "val"), 0)
            draw = benchmark.stable_seed(sample["key"], 0, benchmark.NOISE_NAMESPACE)
            expected = old[sample["key"], "0"]
            if int(expected["noise_seed"]) != draw:
                raise ValueError("The check uses a different fixed validation seed")
            noise = torch.randn(truth.shape, device="cuda", generator=torch.Generator(device="cuda").manual_seed(draw))
            signature = prediction_signature(noise)
            prediction, seconds = sampled(model, obs, draw, cfg["sampling_steps"])
            metrics = benchmark.compute_metrics(benchmark.reflectance(prediction[0]), benchmark.reflectance(truth[0]),
                                                ergas_ratio=1 / 16)
            results.append({"arm": arm, "key": sample["key"], "draw": draw, "noise_sha256": signature,
                            "same_noise_as_saved_laptop_probe": signature == reference_noise["val"][sample["key"]],
                            "previous_rmse": float(expected["rmse"]), "replay_rmse": metrics["rmse"],
                            "seconds": seconds})
        del model
    return results
