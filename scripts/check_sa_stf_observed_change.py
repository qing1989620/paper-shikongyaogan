"""Check the approved baseline adapter and structural arm on a real training tile."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import torch

from run_sa_stf_training_benchmark import (
    Patches, StaticConditionCache, batch, cuda_settings, stable_seed, write_checkpoint,
)
from sa_stf_observed_change import ObservedChangeFramework
from sa_stf_terminal_event import event_targets
from sa_stf_training_framework import NOISE_NAMESPACE, down


def training_tile():
    dataset = Patches("LGC", "train")
    index = next((i for i, path in enumerate(dataset.files)
                  if path.stem == "train0_r0512_c2560"), 0)
    for i in (index, *range(len(dataset))):
        sample, _, obs, truth = batch(dataset, i)
        if event_targets(obs, truth)[4].sum().item() >= 64:
            return sample["key"], obs, truth
    raise ValueError("No event-bearing training tile found for the gradient check")


def weights_signature(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def shared_signature(network):
    state = network.sampler.model_x0.state_dict()
    if network.observation_decoder is not None:
        prefix = f"image_fusion.{len(network.sampler.model_x0.image_fusion) - 1}.fusion."
        state = {name.replace(".fusion.original.", ".fusion."): tensor
                 for name, tensor in state.items()
                 if not name.startswith(prefix) or name.startswith(prefix + "original.")}
    return weights_signature(state)


def optimizer_for(model, cfg):
    return torch.optim.Adam(model.parameters_to_train(), lr=cfg["adam_lr"], foreach=False)


def optimization_step(model, optimizer, cfg, obs, truth, t, noise):
    torch.cuda.synchronize()
    started = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, *_ = model.training_loss(obs, truth, t, noise, 1)
    loss.backward()
    size = torch.nn.utils.clip_grad_norm_(
        model.parameters_to_train(), cfg["gradient_clip"], error_if_nonfinite=True,
    )
    optimizer.step()
    torch.cuda.synchronize()
    return float(loss.detach()), float(size), time.perf_counter() - started


def native_parity(model, obs, truth, t, noise, draw):
    native_inputs = {"HR": truth, "LR": obs["c1"], "Ref0": obs["f0"],
                     "RefSR0": obs["c0"], "Ref1": obs["f3"], "RefSR1": obs["c3"]}
    model.eval()
    with torch.no_grad(), patch("torch.randint", return_value=t):
        original_loss, _ = model.sampler(native_inputs, current_epoch=1, noise=noise)
        adapted_loss, *_ = model.training_loss(obs, truth, t, noise, 1)
        torch.testing.assert_close(adapted_loss, original_loss)
        noisy = model.q_state(truth, obs["c1"], t, noise)
        initial = model.estimate(noisy, t, obs)[0].clone()
    with torch.inference_mode():
        cache = StaticConditionCache(model.sampler.model_x0)
        cache.enabled = True
        torch.manual_seed(draw)
        original = model.sampler.DDIM(*(obs[k] for k in ("c1", "f0", "c0", "f3", "c3")))
        adapted = model.sample(obs, draw)
        cache.clear()
        cache.enabled = False
        torch.testing.assert_close(adapted, original, atol=2e-6, rtol=1e-5)
    return initial, float((adapted - original).abs().max()), float((adapted_loss - original_loss).abs())


def prepared_step(cfg, arm):
    cuda_settings()
    key, obs, truth = training_tile()
    draw = stable_seed(f"{cfg['seed']}/0/{key}", 0, f"{NOISE_NAMESPACE}_train")
    generator = torch.Generator(device="cuda").manual_seed(draw)
    t = torch.randint(0, 100, (1,), device="cuda", generator=generator)
    noise = torch.randn(truth.shape, device="cuda", generator=generator)
    model = ObservedChangeFramework(arm, "cuda", cfg["author_schedule_epochs"],
                                    cfg["seed"], training=True).train()
    model.sampler.loss_pre.eval()
    return model, optimizer_for(model, cfg), key, obs, truth, t, noise, draw


def prediction_signature(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def check_native(cfg):
    native, optimizer, key, obs, truth, t, noise, draw = prepared_step(cfg, "native")
    shared = shared_signature(native)
    initial, ddim_error, loss_error = native_parity(native, obs, truth, t, noise, draw)
    native.train()
    native.sampler.loss_pre.eval()
    torch.cuda.reset_peak_memory_stats()
    native_loss, native_norm, native_seconds = optimization_step(native, optimizer, cfg, obs, truth, t, noise)
    native_mib = torch.cuda.max_memory_allocated() / 2**20
    print(f"Original training and 50-step parity verified, peak {native_mib:.0f} MiB", flush=True)
    return {
        "tile": key, "initial_shared_weights_sha256": shared, "author_ddim_max_abs_error": ddim_error,
        "author_loss_abs_error": loss_error, "initial_prediction_sha256": prediction_signature(initial),
        "native": {"loss": native_loss, "gradient_norm": native_norm, "seconds": native_seconds,
                   "peak_allocated_mib": native_mib},
    }


def check_candidate(out: Path, cfg, reference):
    model, optimizer, key, obs, truth, t, noise, draw = prepared_step(cfg, "observed_change")
    if key != reference["tile"] or shared_signature(model) != reference["initial_shared_weights_sha256"]:
        raise ValueError("A shared author parameter was initialized differently")
    with torch.no_grad():
        candidate = model.estimate(model.q_state(truth, obs["c1"], t, noise), t, obs)[0]
        if prediction_signature(candidate) != reference["initial_prediction_sha256"]:
            raise ValueError("The structural arm changed the prediction before its first update")
    torch.cuda.reset_peak_memory_stats()
    change_loss, change_norm, change_seconds = optimization_step(model, optimizer, cfg, obs, truth, t, noise)
    fusion = model.sampler.model_x0.image_fusion[-1].fusion
    gradients = {name: float(layer.weight.grad.detach().abs().sum()) for name, layer in (
        ("deep_fusion", fusion.proposal[-1]), ("coarse_amplitude", model.observation_decoder.magnitude[-1]),
        ("fine_detail", model.observation_decoder.structure[-1]),
    )}
    if min(gradients.values()) <= 0:
        raise ValueError(f"An approved structural branch has no gradient on the real training tile: {gradients}")
    del fusion
    change_mib = torch.cuda.max_memory_allocated() / 2**20
    print(f"Structural branch gradients verified, peak {change_mib:.0f} MiB", flush=True)

    with TemporaryDirectory(prefix="preflight_", dir=out) as directory:
        path = Path(directory) / "resume.pth"
        write_checkpoint(path, {"weights": model.denoiser_weights(), "optimizer": optimizer.state_dict(),
                                "updates": 1, "cursor": 1})
        expected, *_ = optimization_step(model, optimizer, cfg, obs, truth, t, noise)
        expected_weights = weights_signature(model.state_dict())
        optimizer.zero_grad(set_to_none=True)
        optimizer.state.clear()
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model.load_denoiser_weights(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        if (saved["updates"], saved["cursor"]) != (1, 1):
            raise ValueError("Resume position did not survive serialization")
        del saved
        resumed, *_ = optimization_step(model, optimizer, cfg, obs, truth, t, noise)
        torch.testing.assert_close(resumed, expected, rtol=0, atol=0)
        if weights_signature(model.state_dict()) != expected_weights:
            raise ValueError("The resumed optimization step changed the network update")

    del optimizer
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    model.eval()
    with torch.inference_mode():
        correction, amplitude = model.observation_decoder.correction(candidate, obs)
        mean_error = float((down(correction) - amplitude).abs().max())
        torch.testing.assert_close(down(correction), amplitude, rtol=0, atol=1e-6)
        gaps = obs["gaps"]
        weight = (gaps[:, :1] / gaps.sum(dim=1, keepdim=True))[..., None, None]
        no_change = dict(obs, c1=torch.lerp(obs["c0"], obs["c3"], weight))
        zero, _ = model.observation_decoder.correction(candidate, no_change)
        if zero.count_nonzero().item():
            raise ValueError("A zero observed deviation changed the coarse-to-fine correction")
        calls = []
        hook = model.sampler.model_x0.register_forward_hook(lambda *_: calls.append(1))
        cache = StaticConditionCache(model.sampler.model_x0)
        cache.enabled = True
        prediction = model.sample(obs, draw)
        hook.remove()
        cache.clear()
        if len(calls) != cfg["sampling_steps"] or not torch.isfinite(prediction).all():
            raise ValueError("The structural arm did not produce a finite 50-step prediction")
        try:
            model.sample(dict(obs, f1=truth), draw)
        except ValueError as error:
            if "target fine image" not in str(error):
                raise
        else:
            raise ValueError("The sampling path accepted a target fine image")

    return {
        **reference, "initial_candidate_prediction_equal": True,
        "observed_change": {"loss": change_loss, "gradient_norm": change_norm, "seconds": change_seconds,
                            "peak_allocated_mib": change_mib, "branch_gradient_l1": gradients},
        "decode_mean_max_abs_error": mean_error, "zero_observed_deviation_exact": True,
        "sample_calls": len(calls), "target_fine_rejected": True,
        "resumed_next_step_loss_and_weights_equal": True,
    }
