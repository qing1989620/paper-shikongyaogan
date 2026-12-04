"""Matched warm-start training of native SA-STF and counterfactual controls."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from cache_sa_stf_lgc import AUTHOR_PROTOCOL, LGCScene
from evaluate_sa_stf_refinement import write_csv
from run_flood_diagnostics import AUTHOR_HASH, ROOT, WORK, atomic_json, require_digest, sha
from sa_stf_adapter import build
from sa_stf_counterfactual import (
    ARMS, CELL, INPUTS, ChangeDenoiser, intervention, measured_response, pair_spread, train_loss, vgg_loss,
)

VGG_FILE = WORK / "checkpoints/external/vgg16_bn-6c64b313.pth"
OLD_WEIGHT = WORK / "checkpoints/external/sa_stf_lgc.pth"
TEST_SCENES = {
    "2004-12-28": ("2004-12-12", "2004-12-28", "2005-01-13"),
    "2005-02-14": ("2005-01-29", "2005-02-14", "2005-03-02"),
}


def cuda_settings():
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The matched training protocol uses CUDA BF16 with FP32 updates")


def setup_model(arm, seed, with_loss):
    require_digest(OLD_WEIGHT, AUTHOR_HASH)
    torch.manual_seed(seed)
    sampler, _ = build("cuda")
    if arm in ("capacity", "factorized", "counterfactual"):
        sampler.model_x0 = ChangeDenoiser(sampler.model_x0, arm).to("cuda")
    if with_loss:
        if not sha(VGG_FILE).startswith("6c64b313"):
            raise ValueError("The original VGG weights failed their published hash prefix")
        sampler.loss_pre = vgg_loss(VGG_FILE, "cuda")
    return sampler


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def model_call(sampler, noisy, t, obs):
    if set(obs) != set(INPUTS):
        raise ValueError("The model must receive only the five legal observations")
    result = sampler.get_x0_predict(noisy, t, obs["c1"], obs["f0"], obs["c0"], obs["f3"], obs["c3"])
    return result, getattr(sampler.model_x0, "scale", None)


def real_pass(sampler, obs, target, rng, arm):
    t = torch.randint(0, sampler.timesteps, (1,), generator=rng, device=target.device)
    noise = torch.randn(target.shape, generator=rng, device=target.device)
    noisy = sampler.q_sample(target, obs["c1"] - target, t, noise)
    pred, scale = model_call(sampler, noisy, t, obs)
    return train_loss(sampler, pred, target, arm, scale)


def synthetic_pass(sampler, obs, target, kind, location, rng, arm):
    early, late, alternative, support = intervention(obs, target, kind, location)
    t = torch.full((1,), sampler.timesteps - 1, device=target.device, dtype=torch.long)
    noise = torch.randn(target.shape, generator=rng, device=target.device)
    first, first_scale = model_call(sampler, early["c1"] + noise, t, early)
    if kind == "equivalent":
        oracle = pair_spread(target, alternative) if arm == "counterfactual" else None
        loss = 0.5 * (train_loss(sampler, first, target, arm, first_scale, oracle)
                      + train_loss(sampler, first, alternative, arm, first_scale, oracle))
    else:
        second, second_scale = model_call(sampler, late["c1"] + noise, t, late)
        loss = 0.5 * (train_loss(sampler, first, target, arm, first_scale)
                      + train_loss(sampler, second, alternative, arm, second_scale))
        if arm == "counterfactual":
            loss = loss + 0.35 * measured_response(first[0], second[0], target, alternative, support)
    return loss


def cohort():
    dates = json.loads(AUTHOR_PROTOCOL.read_text(encoding="utf-8"))["LGC_author_train_triples"]
    if set(TEST_SCENES).intersection(d for triple in dates for d in triple):
        raise ValueError("New target dates overlap the author training metadata")
    return [LGCScene(tuple(triple)) for triple in dates]


def step_data(scenes, seed, step, crop):
    rng = np.random.default_rng(np.random.SeedSequence([seed, step]))
    scene = scenes[(step - 1) % len(scenes)]
    index = int(rng.integers(len(scene)))
    item = scene[index]
    row, col = rng.integers((256 - crop) // CELL + 1, size=2) * CELL
    tensors = {k: item[k][None, :, row:row+crop, col:col+crop].contiguous().to("cuda")
               for k in (*INPUTS, "f1")}
    core_noise_seed = int(rng.integers(2**31))
    location = (int(rng.integers(crop // CELL - 1)), int(rng.integers(crop // CELL - 1)),
                int(rng.choice([3, 5, 7, 9])), int(rng.choice([3, 5, 7, 9])))
    info = {"key": item["key"], "row": int(row), "col": int(col), "noise_seed": core_noise_seed,
            "cell_row": location[0], "cell_col": location[1], "shift_y": location[2], "shift_x": location[3]}
    return tensors, info, location


def train(root, arm, seed, steps, crop):
    out = root / f"seed{seed}" / arm
    out.mkdir(parents=True, exist_ok=True)
    cuda_settings()
    scenes = cohort()
    model = setup_model(arm, seed, with_loss=True)
    model.model_x0.train()
    optimizer = torch.optim.Adam(model.model_x0.parameters(), lr=1e-5, foreach=False)
    params = sum(p.numel() for p in model.model_x0.parameters() if p.requires_grad)
    public = ROOT / "docs/SA_STF_TRAINING_REDESIGN.md"
    config = {
        "arm": arm, "seed": seed, "steps": steps, "crop": crop, "batch": 1, "parameters": params,
        "initial_checkpoint_sha256": AUTHOR_HASH, "vgg_sha256": sha(VGG_FILE),
        "warm_start": True, "whole_denoiser_trainable": True, "optimizer": "Adam",
        "learning_rate": 1e-5, "gradient_clip": 1.0, "precision": "BF16 forward, FP32 weights and losses",
        "author_warm_alignment_coefficient": 1e-4, "author_vgg_coefficient": 0.01,
        "train_triples": [list(scene.dates) for scene in scenes],
        "raw_sha256": {p: stamp for scene in scenes for p, stamp in scene.source_sha256.items()},
        "plan_sha256": sha(public), "code_sha256": sha(Path(__file__)),
        "module_sha256": sha(WORK / "tools/sa_stf_counterfactual.py"),
    }
    contract = out / "protocol.json"
    if contract.exists() and json.loads(contract.read_text(encoding="utf-8")) != config:
        raise ValueError(f"Changed training protocol in {out}")
    atomic_json(contract, config)
    resume = out / "resume.pth"
    first, history = 1, []
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        model.model_x0.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        first, history = saved["step"] + 1, saved["history"]
        print(f"{arm} resume at update {first}", flush=True)
        del saved
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for step in range(first, steps + 1):
        inputs, entry, location = step_data(scenes, seed, step, crop)
        truth = inputs.pop("f1")
        rng = torch.Generator(device="cuda").manual_seed(entry["noise_seed"])
        role = {5: "equivalent", 7: "observed"}.get(step % 8, "real")
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if arm == "native_real" or role == "real":
                loss = real_pass(model, inputs, truth, rng, arm)
                if role == "observed":
                    loss = 0.5 * (loss + real_pass(model, inputs, truth, rng, arm))
            else:
                loss = synthetic_pass(model, inputs, truth, role, location, rng, arm)
        if not torch.isfinite(loss):
            raise ValueError(f"Non-finite loss at update {step}")
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.model_x0.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        history.append({"step": step, **entry, "scheduled_case": role, "loss": float(loss.detach()),
                        "gradient_norm": float(gradient), "denoiser_calls": 2 if role == "observed" else 1})
        if step % 16 == 0 or step == steps:
            print(f"{arm} {step}/{steps} loss={fmean(x['loss'] for x in history[-16:]):.6f} "
                  f"elapsed={time.monotonic()-start:.1f}s", flush=True)
        if step % 64 == 0 or step == steps:
            save(resume, {"step": step, "model": model.model_x0.state_dict(),
                          "optimizer": optimizer.state_dict(), "history": history})
    if len(history) != steps:
        raise ValueError("Incomplete training ledger")
    checkpoint = out / "checkpoint.pth"
    save(checkpoint, model.model_x0.state_dict())
    write_csv(out / "training.csv", history)
    atomic_json(out / "COMPLETE.json", {
        "completed_steps": steps, "total_denoiser_calls": sum(item["denoiser_calls"] for item in history),
        "checkpoint_sha256": sha(checkpoint), "protocol_sha256": sha(contract),
        "training_sha256": sha(out / "training.csv"),
        "max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "last_segment_elapsed_seconds": time.monotonic() - start,
    })


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--crop", type=int, choices=(96, 128, 160, 192, 256), default=128)
    a = p.parse_args()
    if a.steps < 8 or a.steps % 8:
        raise ValueError("Use whole real/counterfactual schedule cycles")
    train(a.out, a.arm, a.seed, a.steps, a.crop)


if __name__ == "__main__":
    main()
