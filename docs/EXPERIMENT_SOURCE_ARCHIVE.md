# 实验源码归档

本次补档恢复 SA-STF 开发实验的项目源码，并保存每个早期筛选和重复训练中实际冻结的 Python 文件。同一仓库的定量记录以提交 `1b3b730293feb724e6dcba119c0831baf19707e0` 为基点。

| 记录 | 代码与协议 |
| --- | --- |
| SA-STF 基线及受控训练 | [训练框架](../work/tools/sa_stf_training_framework.py) · [统一训练](../scripts/run_sa_stf_training_benchmark.py) · [分组协议](SA_STF_FULL_TRAINING_PROTOCOL_20261127.md) |
| SA-STF 目标日变化，v4.1 | [模型](../scripts/sa_stf_observed_change.py) · [训练评估](../scripts/run_sa_stf_observed_change.py) · [冻结配置](../work/configs/sa_stf_observed_change_v4_1.json) |
| SA-STF 支持约束解码，v4.2 | [模型](../scripts/sa_stf_supported_boundary.py) · [训练评估](../scripts/run_sa_stf_supported_boundary.py) · [评分](../scripts/score_sa_stf_supported_boundary.py) · [协议](SA_STF_SUPPORTED_BOUNDARY_PROTOCOL_20261201.md) |
| SA-STF 观测区间，v4.3 | [模型](../scripts/sa_stf_observation_interval.py) · [训练评估](../scripts/run_sa_stf_observation_interval.py) · [BI-V150 初始化](../scripts/sa_stf_portable_initialization.py) · [协议](SA_STF_OBSERVATION_INTERVAL_PROTOCOL_20261201.md) |
| 洪水诊断及 I10 两种子消融 | [汇总记录](../work/results/research_2026/diagnostics_20261126/RESULTS.md) · [洪水诊断](../scripts/run_flood_diagnostics.py) · [I10 固定权重消融](../scripts/i10_probe.py) |
| 较早的筛选与重复实验 | [定量记录及运行时源码](../work/runs/research_2026) · [实验总计划](EXPERIMENT_PLAN.md) |

数据来源、官方许可和重建入口见[数据手册](DATASET_MANUAL.md)。第三方框架版本见[上游锁定清单](../work/configs/upstreams.json)。各次实验的配置及评分随结果目录保存，历史权重仍以已有发行版和本地检查点包为准。

