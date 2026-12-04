"""Render representative LGC cases from the saved first-noise predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from run_flood_diagnostics import MODELS, Patches, cell_reduce, expand_cells, make_masks, reflectance, rms
from summarize_diagnostic_runs import read_csv
from torch.utils.data import default_collate

AMPLITUDE = LinearSegmentedColormap.from_list(
    "change_strength", ["#3d26a8", "#483fdf", "#2683f5", "#0ebbc6", "#6bce58", "#faee24"]
)


def choose_cases(tiles):
    localization = [r for r in tiles if int(r["sa_repeated_localization"])]
    transient = [r for r in tiles if int(r["event_pixels"]) >= 64]
    cases = []
    if localization:
        row = max(localization, key=lambda r: float(r["sa_stf_misplaced_cell_mean"]))
        cases.append(("Boundary localization", row))
    if transient:
        row = max(transient, key=lambda r: int(r["event_pixels"]) * (1 - float(r["sa_stf_event_recall"])))
        cases.append(("Transient change", row))
    return cases


def panel_data(root, stem, batch):
    truth = reflectance(batch["f1"][0])
    interp, _, cells, event, _ = make_masks(batch, truth)
    a = {k: reflectance(batch[k][0]) for k in ("f0", "f3", "c0", "c1", "c3")}
    before, after = batch["gaps"][0].tolist()
    tau = before / (before + after)
    coarse_delta = a["c1"] - ((1 - tau) * a["c0"] + tau * a["c3"])
    fields = [expand_cells(rms(cell_reduce(coarse_delta, "mean"))), rms(a["f0"] - a["f3"]), rms(truth - interp)]
    for model in MODELS:
        pred = np.load(root / model / "predictions" / f"{stem}.npy", allow_pickle=False)
        fields.append(rms(pred - interp))
    saf = np.load(root / "sa_stf/predictions" / f"{stem}_saf.npy", allow_pickle=False)
    return fields + [expand_cells(saf)], expand_cells(cells), event


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root / "flood"
    cases = choose_cases(read_csv(root / "tile_diagnostics.csv"))
    if not cases:
        raise ValueError("No recurring cases matched the diagnostic definitions")

    dataset = Patches("LGC", "test")
    index = {path.stem: n for n, path in enumerate(dataset.files)}
    titles = ("Coarse change", "Fine anchor gap", "Fine truth change", "SA-STF change",
              "STFDiff 1-step", "STFDiff 10-step", "SAF stable votes")
    h = 1.6 + 2.33 * len(cases)
    fig = plt.figure(figsize=(14.2, h), facecolor="white")
    gs = fig.add_gridspec(len(cases), 7, left=0.028, right=0.972, top=1 - 0.95 / h,
                          bottom=0.70 / h, wspace=0.055, hspace=0.24)
    fig.text(0.028, 1 - 0.16 / h, "LGC flood  |  13 January 2005", fontsize=19,
             color="#172235", weight="bold", va="top")
    fig.text(0.028, 1 - 0.49 / h, "Aligned 256 px tiles   •   First of three paired noise draws",
             fontsize=10.5, color="#485568", va="top")

    evidence = []
    for row_index, (category, row) in enumerate(cases):
        stem = row["key"].rsplit("/", 1)[-1]
        batch = default_collate([dataset[index[stem]]])
        fields, local_mask, transient_mask = panel_data(root, stem, batch)
        region = local_mask if category == "Boundary localization" else transient_mask
        axes = [fig.add_subplot(gs[row_index, col]) for col in range(7)]
        a0 = axes[0].get_position()
        count_note = (f"{int(row['local_cells'])} eligible cells" if category == "Boundary localization"
                      else f"{int(row['event_pixels']):,} eligible pixels")
        fig.text(0.028, a0.y1 + 0.15 / h, f"{category}   |   {stem}   |   {count_note}",
                 fontsize=10.5, weight="bold", color="#172235", va="bottom")
        for column, (ax, values) in enumerate(zip(axes, fields, strict=True)):
            is_saf = column == 6
            artist = ax.imshow(values, cmap="Blues" if is_saf else AMPLITUDE, vmin=0,
                               vmax=1 if is_saf else 0.10, interpolation="nearest")
            if column in (0, 2, 3, 4, 5, 6):
                ax.contour(region, levels=[0.5], colors="#ffffff" if not is_saf else "#312e81",
                           linewidths=0.45, alpha=0.82)
            if is_saf:
                saf_artist = artist
            else:
                amplitude_artist = artist
            ax.set_title(titles[column], fontweight="medium", fontsize=9.4, pad=4, color="#172235")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        evidence.append({"type": category, "patch": row["key"], "shown_noise_repeat": 0,
                         "selection": "largest recurring misplaced cell count" if category == "Boundary localization"
                         else "largest mean missed transient area at the fine-change threshold"})

    for x, width, label, artist, ticks in (
        (0.028, 0.51, "Six-band reflectance RMS", amplitude_artist, (0, 0.03, 0.06, 0.1)),
        (0.63, 0.342, "SAF stable channel fraction", saf_artist, (0, 0.5, 1)),
    ):
        axis = fig.add_axes([x, 0.36 / h, width, 0.075 / h])
        bar = fig.colorbar(artist, cax=axis, orientation="horizontal", ticks=ticks)
        bar.ax.tick_params(labelsize=8, length=2, pad=2)
        bar.outline.set_visible(False)
        fig.text(x, 0.17 / h, label, fontsize=8.6, color="#485568", va="top")
    fig.text(0.972, 0.17 / h, "Outline marks the eligible diagnostic region",
             fontsize=8.6, color="#485568", va="top", ha="right")
    for suffix in ("png", "pdf"):
        fig.savefig(root / f"flood_cases.{suffix}", dpi=300)
    plt.close(fig)
    (root / "case_selection.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
