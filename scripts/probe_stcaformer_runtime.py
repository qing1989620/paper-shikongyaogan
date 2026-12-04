"""Check native STCAFormer architecture and per-tile training cost on six bands."""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
import time
import types
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from run_flood_diagnostics import Patches, WORK, atomic_json, sha

UPSTREAM = WORK / "repos/STCAFormer"
SOURCES = ("model.py", "STF.py", "DPU.py", "MSSF.py")


def author_network():
    sys.path.insert(0, str(UPSTREAM))
    path = UPSTREAM / "model.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    # The three trailing statements run the author's demonstration at import.
    keep = (ast.Import, ast.ImportFrom, ast.ClassDef)
    tree.body = [node for node in tree.body if isinstance(node, keep)]
    module = types.ModuleType("stcaformer_architecture")
    exec(compile(tree, str(path), "exec"), module.__dict__)
    return module.STCAFormer(indim=6, outdim=6)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    model = author_network().to("cuda").train()
    batch = next(iter(DataLoader(Patches("LGC", "train", 1), batch_size=1, num_workers=0)))
    fine, coarse, truth = [(batch[key].to("cuda") + 1) * 0.5 for key in ("f0", "c1", "f1")]
    # Windows across levels require dimensions divisible by 96; 288 covers the common tile.
    fine, coarse = (F.pad(v, (16, 16, 16, 16), mode="reflect") for v in (fine, coarse))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.monotonic()
    whole = model(fine, coarse)
    cropped = whole[..., 16:-16, 16:-16]
    if cropped.shape != truth.shape or not torch.isfinite(cropped).all():
        raise ValueError("Invalid STCAFormer output on the common input grid")
    torch.cuda.synchronize()
    forward_seconds = time.monotonic() - started
    loss = F.l1_loss(cropped, truth)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(grad).all() for grad in grads):
        raise ValueError("Non-finite or missing STCAFormer gradients")
    optimizer.step()
    torch.cuda.synchronize()
    atomic_json(args.out, {
        "scope": "one random-initialized train step; runtime and shape only",
        "upstream_commit": subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {name: sha(UPSTREAM / name) for name in SOURCES},
        "test_patch": batch["key"][0], "input": ["f0", "c1"], "output_shape": list(cropped.shape),
        "padded_shape": list(fine.shape), "parameter_count": sum(p.numel() for p in model.parameters()),
        "forward_seconds": forward_seconds, "step_seconds": time.monotonic() - started,
        "max_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "max_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "device": torch.cuda.get_device_name(), "checkpoint_available": False,
        "finite_forward_and_backward": True,
    })


if __name__ == "__main__":
    main()
