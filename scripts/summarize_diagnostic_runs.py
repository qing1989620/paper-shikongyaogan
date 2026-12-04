"""Verify the complete flood and I10 ledgers and summarize paired diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median

from i10_probe import CHECKPOINTS, MANIFEST, MANIFEST_SHA256, MODES, require_digest
from run_flood_diagnostics import DATES, MODELS, SEED_NAMESPACE
from train_research_2026 import atomic_json, stable_seed

FLOOD_LABELS = {"sa_stf": "SA-STF 作者权重 50 步", "stfdiff_1": "STFDiff 1 步", "stfdiff_10": "STFDiff 10 步"}
I10_LABELS = {
    "base": "STFDiff 同种子基线",
    "i10_full": "完整 I10",
    "i10_no_coarse_delta": "粗偏差置零",
    "i10_shuffle_coarse_delta": "粗偏差置乱",
    "i10_no_injection": "移除整个新增条件",
}
ARCHIVED_RMSE = {
    42: (0.02508021530488299, 0.024233487150114443),
    123: (0.024722245977156693, 0.02441717321570549),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def expected_pairs(split, namespace):
    manifest = [r for r in read_csv(MANIFEST) if r["dataset"] == "LGC" and r["split"] == split]
    if len(manifest) != 120 or len({r["patch_id"] for r in manifest}) != 120:
        raise ValueError(f"Expected 120 unique LGC {split} tiles")
    pairs = {}
    for row in manifest:
        key = f"LGC/{split}/{row['patch_id']}"
        for repeat in range(3):
            pairs[key, repeat] = (row["target_date"], stable_seed(key, repeat, namespace))
    return pairs


def pair_index(rows, expected):
    index = {(r["key"], int(r["repeat"])): r for r in rows}
    if index.keys() != expected.keys() or len(index) != len(rows):
        raise ValueError("Missing, extra or duplicate tile/noise pairs")
    for pair, row in index.items():
        if (row["date"] if "date" in row else row["target_date"], int(row["noise_seed"])) != expected[pair]:
            raise ValueError(f"Target date or noise seed mismatch at {pair}")
        if not math.isfinite(float(row["rmse"])):
            raise ValueError(f"Nonfinite RMSE at {pair}")
    return index


def summarize_i10(root):
    expected = expected_pairs("val", "validation_v1")
    result = {}
    for seed, checkpoints in CHECKPOINTS.items():
        folder = root / f"seed{seed}"
        report = read_json(folder / "probe_report.json")
        expected_hashes = {mode: cp[1] for mode, cp in checkpoints.items()}
        if (report["checkpoint_seed"] != seed or report["n_patches"] != 120 or report["noise_repeats"] != 3
                or report["manifest_sha256"] != MANIFEST_SHA256 or report["checkpoint_sha256"] != expected_hashes):
            raise ValueError(f"Unexpected I10 experiment provenance for seed {seed}")
        rows = read_csv(folder / "paired_scores.csv")
        condition_rows = read_csv(folder / "conditions.csv")
        expected_keys = {key for key, _ in expected}
        if len(condition_rows) != 120 or {r["key"] for r in condition_rows} != expected_keys:
            raise ValueError(f"Incomplete I10 condition ledger for seed {seed}")
        if len(rows) != len(MODES) * len(expected):
            raise ValueError(f"Incomplete I10 inference ledger for seed {seed}")
        by_mode = {mode: pair_index([r for r in rows if r["mode"] == mode], expected) for mode in MODES}
        reference = by_mode["i10_full"]
        measurements = {}
        for mode, index in by_mode.items():
            deltas = {pair: float(row["rmse"]) - float(reference[pair]["rmse"]) for pair, row in index.items()}
            pixel_max = [float(row["prediction_max_abs_minus_i10_full"]) for row in index.values()]
            measurements[mode] = {
                "mean_rmse": fmean(float(row["rmse"]) for row in index.values()),
                "mean_rmse_minus_full": fmean(deltas.values()),
                "max_abs_rmse_minus_full": max(abs(d) for d in deltas.values()),
                "same_rmse_draws": sum(d == 0.0 for d in deltas.values()),
                "identical_prediction_draws": sum(value == 0.0 for value in pixel_max),
                "max_abs_reflectance_difference": max(pixel_max),
                "mean_prediction_rms_difference": fmean(float(r["prediction_rms_minus_i10_full"]) for r in index.values()),
                "better_tiles_vs_full": sum(fmean(deltas[k, r] for r in range(3)) < 0.0 for k in expected_keys),
                "worse_tiles_vs_full": sum(fmean(deltas[k, r] for r in range(3)) > 0.0 for k in expected_keys),
            }
        for mode, archived in zip(("base", "i10_full"), ARCHIVED_RMSE[seed], strict=True):
            if abs(measurements[mode]["mean_rmse"] - archived) > 2e-7:
                raise ValueError(f"{mode} on seed {seed} disagrees with the archived fixed-noise score")
        result[seed] = {
            "date": next(iter(expected.values()))[0],
            "patches": 120, "paired_draws_per_mode": 360, "modes": measurements,
            "checkpoint_epochs": report["checkpoint_epochs_by_model"],
            "tiles_with_channel_0_dominant_at_every_pixel": sum(
                float(row["channel_0_occupancy"]) == 1.0 for row in condition_rows
            ),
            "median_condition": {
                k: median(float(row[k]) for row in condition_rows)
                for k in condition_rows[0] if k != "key"
            },
        }
    return result


def ratio(num, den):
    return num / den if den else 0.0


def flood_measurements(rows, first_draw, repeats=3):
    def total(name, source=rows):
        return math.fsum(float(row[name]) for row in source)

    precision = ratio(total("local_pred_boundary_hit"), total("local_pred_boundary"))
    recall = ratio(total("local_true_boundary_hit"), total("local_true_boundary"))
    local_n, event_n, stable_n = (total(k) for k in ("local_cells", "event_pixels", "stable_pixels"))
    values = {
        "mean_rmse": fmean(float(r["rmse"]) for r in rows),
        "mean_ssim": fmean(float(r["ssim"]) for r in rows),
        "mean_sam_rad": fmean(float(r["sam_rad"]) for r in rows),
        "mean_ergas": fmean(float(r["ergas"]) for r in rows),
        "mean_cc": fmean(float(r["cc"]) for r in rows if r["cc"]),
        "local_cells": int(total("local_cells", first_draw)),
        "local_tiles": sum(int(r["local_cells"]) > 0 for r in first_draw),
        "local_coarse_error_rmse": math.sqrt(ratio(total("local_coarse_error_cell_mse_sum"), local_n)),
        "local_detail_rmse": math.sqrt(ratio(total("local_detail_error_cell_mse_sum"), local_n)),
        "local_coarse_fit_cell_fraction": ratio(total("local_coarse_fit_cells"), local_n),
        "local_coarse_fit_high_detail_fraction": ratio(total("local_coarse_fit_high_detail_error_cells"), local_n),
        "local_coarse_fit_missed_and_extra_fraction": ratio(total("local_coarse_fit_missed_and_extra_cells"), local_n),
        "local_coarse_fit_missed_and_extra_average_cell_count": total("local_coarse_fit_missed_and_extra_cells") / repeats,
        "local_change_iou": ratio(
            total("local_true_positive"), sum(total(f"local_{x}") for x in ("true_positive", "false_positive", "false_negative"))
        ),
        "local_boundary_f1": ratio(2 * precision * recall, precision + recall),
        "event_pixels": int(total("event_pixels", first_draw)),
        "event_tiles_at_least_64_px": sum(int(r["event_pixels"]) >= 64 for r in first_draw),
        "event_rmse": math.sqrt(ratio(total("event_error_pixel_mse_sum"), event_n)),
        "event_recall": ratio(total("event_recalled_pixels"), event_n),
        "event_below_half_threshold_fraction": ratio(total("event_below_half_threshold_pixels"), event_n),
        "stable_pixels": int(total("stable_pixels", first_draw)),
        "stable_rmse": math.sqrt(ratio(total("stable_error_pixel_mse_sum"), stable_n)),
        "stable_false_alarm_rate": ratio(total("stable_false_alarm_pixels"), stable_n),
    }
    if "event_saf_stable_vote_sum" in rows[0]:
        majority_stable = total("event_saf_stable_majority_pixels")
        weak_response = total("event_below_half_threshold_pixels")
        stable_weak_response = total("event_saf_stable_majority_low_response_pixels")
        values.update({
            "event_saf_mean_stable_channel_fraction": ratio(total("event_saf_stable_vote_sum"), event_n),
            "event_saf_majority_stable_fraction": ratio(majority_stable, event_n),
            "event_weak_response_given_saf_majority_stable": ratio(stable_weak_response, majority_stable),
            "event_weak_response_given_saf_not_majority_stable": ratio(
                weak_response - stable_weak_response, event_n - majority_stable
            ),
        })
    return values


def summarize_flood(root):
    expected = expected_pairs("test", SEED_NAMESPACE)
    expected_keys = sorted({key for key, _ in expected})
    by_model, measurements = {}, {}
    for model, steps in MODELS.items():
        folder = root / model
        protocol, complete = (read_json(folder / name) for name in ("protocol.json", "COMPLETE.json"))
        require_digest(folder / "protocol.json", complete["protocol_sha256"])
        require_digest(folder / "per_patch.csv", complete["per_patch_sha256"])
        if (protocol["steps"] != steps or protocol["dates"] != list(DATES) or protocol["patches"] != 120
                or protocol["manifest_sha256"] != MANIFEST_SHA256 or protocol["repeats"] != 3
                or complete["predictions"] != len(expected)):
            raise ValueError(f"Wrong flood experiment provenance for {model}")
        rows = read_csv(folder / "per_patch.csv")
        by_model[model] = pair_index(rows, expected)
        first_draw = [row for row in rows if row["repeat"] == "0"]
        for key in expected_keys:
            pred_dir = folder / "predictions"
            stem = key.rsplit("/", 1)[-1]
            if not (pred_dir / f"{stem}.npy").is_file():
                raise ValueError(f"Missing archived flood prediction {key}")
            if model == "sa_stf" and not (pred_dir / f"{stem}_saf.npy").is_file():
                raise ValueError(f"Missing archived SAF mask {key}")
        measurements[model] = flood_measurements(rows, first_draw)

    common_fields = ("event_pixels", "local_cells", "stable_pixels", "n_valid_pixels", "local_true_boundary")
    tiles = []
    for key in expected_keys:
        author_rows = [by_model["sa_stf"][key, r] for r in range(3)]
        first = author_rows[0]
        tile = {"key": key, **{field: int(first[field]) for field in common_fields}}
        for model, index in by_model.items():
            draws = [index[key, r] for r in range(3)]
            if any(row[field] != first[field] for row in draws for field in common_fields):
                raise ValueError(f"Comparison masks differ for {key}")
            stats = flood_measurements(draws, [draws[0]])
            tile[f"{model}_rmse"] = stats["mean_rmse"]
            tile[f"{model}_boundary_f1"] = stats["local_boundary_f1"] if tile["local_cells"] else None
            tile[f"{model}_misplaced_cell_mean"] = stats["local_coarse_fit_missed_and_extra_average_cell_count"]
            tile[f"{model}_event_rmse"] = stats["event_rmse"] if tile["event_pixels"] else None
            tile[f"{model}_event_recall"] = stats["event_recall"] if tile["event_pixels"] else None
            tile[f"{model}_event_weak_response"] = stats["event_below_half_threshold_fraction"] if tile["event_pixels"] else None
        tile["sa_repeated_localization"] = int(sum(
            int(row["local_coarse_fit_missed_and_extra_cells"]) > 0 for row in author_rows
        ) >= 2)
        tile["sa_repeated_transient_underresponse"] = int(tile["event_pixels"] >= 64 and sum(
            2 * int(row["event_below_half_threshold_pixels"]) >= int(row["event_pixels"]) for row in author_rows
        ) >= 2)
        tile["sa_repeated_transient_low_recall"] = int(tile["event_pixels"] >= 64 and sum(
            2 * int(row["event_recalled_pixels"]) < int(row["event_pixels"]) for row in author_rows
        ) >= 2)
        tiles.append(tile)

    measurements["sa_stf"]["tiles_repeated_localization"] = sum(t["sa_repeated_localization"] for t in tiles)
    measurements["sa_stf"]["tiles_repeated_transient_underresponse"] = sum(t["sa_repeated_transient_underresponse"] for t in tiles)
    measurements["sa_stf"]["tiles_repeated_transient_low_recall"] = sum(t["sa_repeated_transient_low_recall"] for t in tiles)
    return measurements, tiles


def write_report(root, flood, tiles, i10):
    for row in tiles:
        row["sa_minus_stfdiff_10_rmse"] = row["sa_stf_rmse"] - row["stfdiff_10_rmse"]
    with (root / "flood/tile_diagnostics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(tiles[0]))
        writer.writeheader()
        writer.writerows(tiles)
    atomic_json(root / "summary.json", {"flood_dates": list(DATES), "flood": flood, "i10": i10})

    sa = flood["sa_stf"]
    lines = [
        "# LGC 强基线诊断与 I10 固定权重消融",
        "",
        "## 洪水场景",
        "",
        "2004-12-28 → 2005-01-13 → 2005-01-29。比较相同的 120 个 256 × 256 块，每块使用相同的 3 个初始噪声种子。"
        "SA-STF 使用作者 LGC 权重和原版 50 步 η=0 采样。固定观测的中间特征在同块内复用，两个全尺寸块的逐步重算与复用输出逐位一致。"
        "STFDiff 的 1 步和 10 步都使用项目已有的同一权重。这里是已使用过的单个洪水目标日，训练配方各自沿用检查点的原设置。",
        "",
        "| 模型 | 全块 RMSE ↓ | 全块 SSIM ↑ | 变化边界 F1 ↑ | 短时变化 RMSE ↓ | 短时变化召回 ↑ | 稳定区误报 ↓ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, stats in flood.items():
        lines.append(f"| {FLOOD_LABELS[model]} | {stats['mean_rmse']:.6f} | {stats['mean_ssim']:.4f} "
                     f"| {stats['local_boundary_f1']:.2%} | {stats['event_rmse']:.6f} "
                     f"| {stats['event_recall']:.2%} | {stats['stable_false_alarm_rate']:.4%} |")
    paired = [r["sa_minus_stfdiff_10_rmse"] for r in tiles]
    lines.extend([
        "",
        f"每块先对 3 次噪声取均值。SA-STF 对照 STFDiff 10 步的配对 RMSE 差为 {fmean(paired):+.6f}，"
        f"其中 {sum(x < 0 for x in paired)}/120 块的 RMSE 更低。"
        "正式主基线由相同训练协议下的实测确定。",
        "",
        f"- **边界位置。** 粗观测有变化、且含细尺度变化边界的候选网格共 {sa['local_cells']:,} 个，"
        f"分布在 {sa['local_tiles']} 块。SA-STF 在 {sa['tiles_repeated_localization']} 块的至少两次推理中，"
        "每次都有网格的粗均值误差 ≤ 0.02，同时该网格内各有至少 16 个细尺度变化漏检像元和误报像元。"
        f"每个噪声平均 {sa['local_coarse_fit_missed_and_extra_average_cell_count']:.1f} 个这样的网格。",
        f"- **目标日短暂变化。** 两端精细参考一致、粗观测有变化且目标真值偏离两端的像元共 {sa['event_pixels']:,} 个。"
        f"在含至少 64 个候选像元的 {sa['event_tiles_at_least_64_px']} 块里，"
        f"SA-STF 有 {sa['tiles_repeated_transient_low_recall']} 块在至少两次推理中召回低于 50%。"
        f"按更严格的低响应定义，有 {sa['tiles_repeated_transient_underresponse']} 块在至少两次推理中，"
        "至少半数候选像元的预测变化幅度低于 0.03。",
        "",
        f"- **SAF 分层。** "
        f"短时事件中 {sa['event_saf_majority_stable_fraction']:.2%} 的像元落入 SAF 至少一半通道判为稳定的特征单元。"
        f"两组按 0.03 计算的低响应率分别为 {sa['event_weak_response_given_saf_majority_stable']:.2%}"
        f" 和 {sa['event_weak_response_given_saf_not_majority_stable']:.2%}。"
        "这两组的差异属于分层观察，因果归因需要对 SAF 稳定判定做干预。",
        "",
        "变化幅度按六波段反射率差的 RMS 定义。推理前按场景观测与真值的量级固定阈值。粗变化阈值 0.03，细变化阈值 0.06，"
        "稳定锚阈值 0.02。边界 F1 的容差为 2 个精细像元。粗尺度使用重采样共同网格上的 16 × 16 箱式均值。"
        "候选区域由观测与真值固定，真值只用于评价。面积按像元累计，跨噪声的计数在表中按分母汇总。",
        "",
        "## I10 全量消融",
        "",
        "同一开发目标日 2005-03-02。seed 42 与 seed 123 各使用 120 块 × 3 个固定噪声。"
        "两次均为固定权重单步推理。表内 ΔRMSE 为消融值减完整 I10 的配对均值。预测差为反射率单位。",
        "",
        "| 权重种子 | 条件 | RMSE ↓ | ΔRMSE | 与完整 I10 逐像元一致 | 最大绝对预测差 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for seed, result in i10.items():
        for mode, stats in result["modes"].items():
            lines.append(f"| {seed} | {I10_LABELS[mode]} | {stats['mean_rmse']:.9f} "
                         f"| {stats['mean_rmse_minus_full']:+.3e} | {stats['identical_prediction_draws']}/360 "
                         f"| {stats['max_abs_reflectance_difference']:.3e} |")
    lines.extend(["", "中间条件统计记录训练后的潜在通道分布。表内 RMS 和熵为 120 块中位数。", "",
                  "| 权重种子 | I10 最佳轮 | 中间条件熵（nat） | 粗偏差 RMS | 置零后注入改变量 RMS | 置乱后注入改变量 RMS |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for seed, result in i10.items():
        stats = result["median_condition"]
        lines.append(f"| {seed} | {result['checkpoint_epochs']['i10_unmixing']} | {stats['entropy_nat']:.3e} "
                     f"| {stats['coarse_delta_rms']:.3e} | {stats['delta_removal_injection_change_rms']:.3e} "
                     f"| {stats['shuffle_injection_change_rms']:.3e} |")
    delta_max = max(abs(result["modes"][mode]["mean_rmse_minus_full"]) for result in i10.values()
                    for mode in ("i10_no_coarse_delta", "i10_shuffle_coarse_delta"))
    lines.extend([
        "",
        "两种粗偏差干预和全条件移除的结果可以配对核对。移除整个注入使两组 RMSE 都上升约 0.001，"
        f"粗偏差置零或置乱引起的均值变化最大为 {delta_max:.2e}。"
        f"潜在通道 0 在 seed 42 的 {i10[42]['tiles_with_channel_0_dominant_at_every_pixel']}/120 块"
        f"和 seed 123 的 {i10[123]['tiles_with_channel_0_dominant_at_every_pixel']}/120 块内逐像元占优。"
        "这些是已训练权重的推理响应。",
        "",
        "置零消除了新增通道中的粗观测时间残差。置乱在同一块内联合打乱 32 × 32 子块的位置，保留子块内的八通道值。"
        "三个 I10 干预均保留训练权重与原有五个观测输入，仅更换或去除新增注入特征。",
        "",
        "完整逐块指标、输入与检查点哈希、三个固定噪声的种子以及洪水实验第一个噪声的全尺寸预测均保存在本目录。",
        "",
        "[洪水案例图](flood/flood_cases.png) · [洪水逐块对照](flood/tile_diagnostics.csv) · "
        "[I10 seed 42 明细](i10/seed42/paired_scores.csv) · [I10 seed 123 明细](i10/seed123/paired_scores.csv)",
    ])
    (root / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    flood, tiles = summarize_flood(args.root / "flood")
    i10 = summarize_i10(args.root / "i10")
    write_report(args.root, flood, tiles, i10)


if __name__ == "__main__":
    main()
