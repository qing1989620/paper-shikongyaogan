# SA-STF v4.3 观测区间实验归档

逐格区间组在 LGC 和 CIA 各改善 3 项、退步 6 项，合计 **6 项改善、12 项退步，未达到预登记的项目验收标准**。两个数据集的事件区 RMSE、边界 F1 和光谱角 SAM 均改善，整体 RMSE 和稳定区 RMSE 均上升。 [冻结方案](../../../docs/SA_STF_OBSERVATION_INTERVAL_PROTOCOL_20261201.md) · [测试对照](../../../work/results/research_2026/sa_stf_observation_interval_20261202/comparisons.csv)

## 数据与运行记录

2026-12-03 22:23（北京时间），Iluvatar BI-V150（32 GiB）上的 18 个阶段完成。两组新增模型各使用种子 42、1,494 个训练图块、40 轮和 14,960 次更新。四组评测使用同一张卡、50 步 FP32 DDIM 和每图块 3 组配对噪声。归档包含 7,884 条按图块和噪声配对的推理记录以及两项同检查点消融。 [资源记录](../../../work/results/research_2026/sa_stf_observation_interval_20261202/resources.csv) · [完整性凭证](../../../work/results/research_2026/sa_stf_observation_interval_20261202/COMPLETE.json)

[公开实验数据索引](../../../docs/EXPERIMENT_DATA.md) · [归档凭证](ARCHIVE_COMPLETE.json) · [完整性校验](../../../docs/EXPERIMENT_DATA_SHA256SUMS.txt)

## 固定日期复验

| 组别 | 对原版改善／退步 | LGC 整体 RMSE ↓ | CIA 整体 RMSE ↓ | LGC 事件 RMSE ↓ | CIA 事件 RMSE ↓ | LGC 边界 F1 ↑ | CIA 边界 F1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SA-STF 原版 | — | 0.022548 | 0.028057 | 0.044487 | 0.077582 | 0.2941 | 0.1656 |
| v4.2 格内版 | 13／5 | 0.022823 | 0.029049 | 0.041454 | 0.066837 | 0.4044 | 0.4116 |
| v4.3 逐格区间 | 6／12 | 0.025071 | 0.032755 | 0.038449 | 0.064266 | 0.4193 | 0.4355 |
| v4.3 块内统一宽度 | 7／11 | 0.024561 | 0.030803 | 0.036831 | 0.066816 | 0.4431 | 0.4368 |

主对照中，LGC 和 CIA 的整体 RMSE 分别上升 **11.19%** 和 **16.74%**。RMSE 差值的配对空间自助抽样 95% 区间分别为 [0.001793, 0.003268] 和 [0.003079, 0.006883]，两地在三个推理噪声下均上升。稳定区 RMSE 分别上升 16.17% 和 43.73%，事件区 RMSE 分别下降 13.57% 和 17.16%。逐格组相对 v4.2 格内版和块内统一宽度组都只改善 4 项、退步 14 项。 [同机评分总表](../../../work/results/research_2026/sa_stf_observation_interval_20261202/summary.csv) · [配对差值与区间](../../../work/results/research_2026/sa_stf_observation_interval_20261202/comparisons.csv)

低误报检测的代价集中在 LGC。在稳定区误报率上限 0.1% 的测试阈值扫描中，原版事件召回率为 29.93%，逐格组为 0.69%，达到这一误报约束所需阈值由 0.052 升至 0.174。使用各组的验证集固定阈值时，逐格组在 LGC 和 CIA 的测试误报率分别为 0.340% 和 0.386%。五个复验日期的整体 RMSE 都高于原版，其中 CIA 2002-04-27 由 0.023685 增至 0.033638。 [阈值与评分](../../../work/results/research_2026/sa_stf_observation_interval_20261202/summary.csv) · [逐日期评分](../../../work/results/research_2026/sa_stf_observation_interval_20261202/observation_by_date.csv) · [误差增幅较大的图块](../../../work/results/research_2026/sa_stf_observation_interval_20261202/failure_cases.csv)

## 同检查点验证消融

| 逐格组检查点的推理设置 | LGC 验证 RMSE ↓ | CIA 验证 RMSE ↓ |
| --- | ---: | ---: |
| 逐格区间与幅度限制 | 0.031838 | 0.030104 |
| 用块内平均宽度替换逐格宽度 | 0.031843 | 0.030047 |
| 关闭幅度限制 | 0.034059 | 0.033030 |

相对关闭幅度限制，启用限制使两地验证 RMSE 分别降低 6.52% 和 8.86%。替换为空间平均宽度时，LGC 的 RMSE 增加约 0.000006，CIA 降低约 0.000058。这表明幅度限制对这组已训练权重有作用，逐格宽度的额外收益在这两组验证数据中很小。独立从零训练的块内统一宽度组在两个测试集上的整体 RMSE 也都更低。 [同检查点消融表](../../../work/results/research_2026/sa_stf_observation_interval_20261202/interventions.csv) · [独立训练组对照](../../../work/results/research_2026/sa_stf_observation_interval_20261202/comparisons.csv)

逐格组的粗观测中心相对直接使用 MODIS，在 LGC 和 CIA 的复验 RMSE 分别降低 24.85% 和 22.90%。最终输出的粗格 RMSE 相对 SA-STF 原版分别上升 8.48% 和 21.19%。名义 90% 的区间在两地实际覆盖 64.98% 和 73.92%。当前证据支持粗观测中心估计和事件区重建的局部收益，整体重建和区间覆盖仍有明显差距。复验使用已见日期及单一训练种子，三次重复对应推理噪声。 [区间覆盖及粗格误差](../../../work/results/research_2026/sa_stf_observation_interval_20261202/summary.csv)
