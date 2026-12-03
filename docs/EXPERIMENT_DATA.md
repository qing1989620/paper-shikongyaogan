# 实验数据归档

本索引覆盖截至 2026 年 12 月 3 日已保存的历轮实验数据。清单记录 1,507 份文件，其中有 404 张 CSV 表和 1,074 份 JSON 记录。评分表包含正向、退步和消融结果。 [逐文件 SHA-256](EXPERIMENT_DATA_SHA256SUMS.txt)

| 阶段 | 数据入口 |
| --- | --- |
| LGC 与 CIA 早期实验、结构消融和推理探索 | [历史全量评分](../work/results/FINAL_ALL_EXPERIMENTS.csv) · [使用说明](../work/results/README.md) · [早期训练曲线](../work/logs/legacy/) |
| 14 个备选机制、初筛及两组种子复验 | [按运行划分的配置、训练曲线和逐块验证](../work/runs/research_2026/) · [阶段定稿数据](../work/paper/research_2026/stage_final_20261125/evidence/) · [配对区间](../work/paper/research_2026/stage_final_20261125/evidence/pair_intervals.csv) |
| SA-STF 原版复现、洪水失效诊断及 I10 消融 | [原版复现](../work/results/research_2026/sa_stf_unified_20261126/) · [失效与 I10 消融](../work/results/research_2026/diagnostics_20261126/) · [其他移植试验](../work/results/research_2026/sota_refinement_20261126/) |
| 统一训练协议下的 SA-STF 训练端改动 | [训练歧义控制](../work/results/research_2026/sa_stf_train_ambiguity_20261126/) · [全基准对照](../work/results/research_2026/sa_stf_whole_benchmark_20261127/) · [终端事件实验](../work/results/research_2026/sa_stf_terminal_event_20261127/) |
| SA-STF v4.1 和 v4.2 | [v4.1 观测变化](../work/results/research_2026/sa_stf_observed_change_20261128/) · [v4.2 支持边界](../work/results/research_2026/sa_stf_supported_boundary_20261201/) |
| SA-STF v4.3 观测区间 | [评测、逐块记录、两项消融和训练曲线](../work/results/research_2026/sa_stf_observation_interval_20261202/) · [评分总表](../work/results/research_2026/sa_stf_observation_interval_20261202/summary.csv) · [配对差值](../work/results/research_2026/sa_stf_observation_interval_20261202/comparisons.csv) · [归档分析](../archive/snapshots/2026-12-03_sa_stf_v4_3/README.md) |

核对 v4.3 时，按完成凭证校验了 6 张总表和 10 份逐图块评测，共 7,884 条推理记录。附随的训练和评测配置沿用各阶段的冻结协议。部分记录中的本机路径已改为可公开的项目相对路径。仓库已收录记录的其他修订保存在日期快照中。 [冻结划分](../work/configs/screening_2026/) · [统一实验方案](EXPERIMENT_PLAN.md) · [数据集手册](DATASET_MANUAL.md) · [历史修订](../archive/snapshots/2026-12-04_experiment_data/)
