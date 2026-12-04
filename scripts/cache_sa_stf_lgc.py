"""Cache paired original 50-step SA-STF predictions for additional LGC dates."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from run_flood_diagnostics import (
    AUTHOR_HASH, DATES, ROOT, SEED_NAMESPACE, WORK, atomic_json, author_runner,
    reflectance, require_digest, sha, stable_seed, unpack,
)
from prepare_patches import LGC_H, LGC_W, lgc_date_map, norm, patch_grid

SCENES = {
    "2005-01-13": DATES,
    "2004-12-12": ("2004-11-26", "2004-12-12", "2004-12-28"),
    "2005-01-29": ("2005-01-13", "2005-01-29", "2005-02-14"),
}
AUTHOR_PROTOCOL = ROOT / "docs/audit/sa_stf_protocol_from_supplement.json"
FLOOD_ARCHIVE = WORK / "results/research_2026/diagnostics_20261126/flood/sa_stf"


class LGCScene(Dataset):
    """The same BSQ normalization, quantization, and 256 px grid as the flood run."""

    def __init__(self, dates):
        self.dates = dates
        self.target = dates[1]
        self.tiles = list(patch_grid(LGC_H, LGC_W))
        days = [date.fromisoformat(d) for d in dates]
        self.gaps = torch.tensor([(days[1] - days[0]).days, (days[2] - days[1]).days], dtype=torch.float32)
        with (ROOT / "docs/audit/raw_file_integrity.csv").open(encoding="utf-8-sig", newline="") as stream:
            manifest = {r["path"]: r["sha256"] for r in csv.DictReader(stream) if r["dataset"] == "LGC"}
        self.arrays = {}
        self.source_sha256 = {}
        for sensor, files in zip(("f", "c"), lgc_date_map(WORK / "data/raw"), strict=True):
            for number, day in zip((0, 1, 3), dates, strict=True):
                path = files[day]
                relative = path.relative_to(ROOT).as_posix()
                require_digest(path, manifest[relative])
                self.source_sha256[relative] = manifest[relative]
                self.arrays[f"{sensor}{number}"] = np.memmap(
                    path, dtype="<u2", mode="r", shape=(6, LGC_H, LGC_W)
                )
        if len(self.tiles) != 120:
            raise ValueError("The common ROI must have 120 tiles")

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, index):
        row, col = self.tiles[index]
        key = f"test_r{row:04d}_c{col:04d}"
        group = "test" if self.target == DATES[1] else self.target
        data = {}
        for band_set, array in self.arrays.items():
            raw = array[:, row:row + 256, col:col + 256]
            data[band_set] = torch.from_numpy(norm(raw).astype(np.float16).astype(np.float32))
        return {**data, "gaps": self.gaps, "key": f"LGC/{group}/{key}", "date": self.target}


def cache_predictions(root, dates, repeats):
    audit = json.loads(AUTHOR_PROTOCOL.read_text(encoding="utf-8"))
    training_dates = {d for triple in audit["LGC_author_train_triples"] for d in triple}
    require_digest(WORK / "checkpoints/external/sa_stf_lgc.pth", AUTHOR_HASH)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("This cache run uses the CUDA evaluation protocol")
    infer, reset, _ = author_runner("cuda")
    for target in dates:
        if target in training_dates:
            raise ValueError(f"Target exposed in the author training dates: {target}")
        scene = LGCScene(SCENES[target])
        out = root / target
        out.mkdir(parents=True, exist_ok=True)
        protocol = {
            "dates": list(scene.dates), "roi": "120 non-overlapping 256 px tiles, top-left 2560x3072",
            "checkpoint_sha256": AUTHOR_HASH, "official_training_target_overlap": False,
            "sources": scene.source_sha256, "native_steps": 50, "eta": 0.0,
            "torch": str(torch.__version__), "device": "cuda", "float": "fp32",
            "seed_namespace": SEED_NAMESPACE, "repeats": repeats,
            "code_sha256": {p.name: sha(p) for p in (Path(__file__), Path(__file__).with_name("run_flood_diagnostics.py"),
                                                    WORK / "tools/sa_stf_adapter.py")},
        }
        contract = out / "protocol.json"
        if contract.exists() and json.loads(contract.read_text(encoding="utf-8")) != protocol:
            raise ValueError(f"Existing cache protocol differs: {out}")
        atomic_json(contract, protocol)
        loader = DataLoader(scene, batch_size=1, num_workers=0)
        ledger = []
        with torch.inference_mode():
            for tile, batch in enumerate(loader, start=1):
                key = batch["key"][0]
                stem = key.rsplit("/", 1)[-1]
                obs, _ = unpack(batch, "cuda")
                reset(True)
                started = time.monotonic()
                for repeat in repeats:
                    seed = stable_seed(key, repeat, SEED_NAMESPACE)
                    path = out / f"{stem}_{repeat}.npy"
                    if not path.exists():
                        pred, _ = infer(obs, seed)
                        array = reflectance(pred[0])
                        if array.shape != (256, 256, 6) or not np.isfinite(array).all():
                            raise ValueError(f"Invalid native prediction for {key}, draw {repeat}")
                        tmp = path.with_suffix(".tmp")
                        with tmp.open("wb") as stream:
                            np.save(stream, array, allow_pickle=False)
                        tmp.replace(path)
                    ledger.append({"key": key, "repeat": repeat, "seed": seed,
                                   "file": path.name, "sha256": sha(path)})
                print(f"{target} {tile}/120 {stem} {time.monotonic() - started:.2f}s", flush=True)
        atomic_json(out / "COMPLETE.json", {"protocol_sha256": sha(contract), "predictions": ledger})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dates", choices=tuple(SCENES), nargs="+", required=True)
    parser.add_argument("--repeats", type=int, choices=(0, 1, 2), nargs="+", default=[0])
    args = parser.parse_args()
    if len(set(args.repeats)) != len(args.repeats):
        raise ValueError("Duplicate noise draws")
    cache_predictions(args.out, args.dates, args.repeats)


if __name__ == "__main__":
    main()
