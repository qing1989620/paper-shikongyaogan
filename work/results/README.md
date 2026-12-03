# 结果使用说明

本目录现有 37 个 CSV 均为历史实验数据。`FINAL_*` 是原来的命名，不代表当前论文主表已经核验完成。

- `lgc_*.csv`、`cia_*.csv`：项目旧训 STFDiff 权重上的采样与校正；旧 `official10` 标签存在 η 配置偏差。
- `{base,lf,hf,bandw,delsup,delta,gate,reinject,full}_lgc_*.csv`：训练或结构变体；`delsup` 的 checkpoint/日志链条不一致，原因解释需撤回待查。
- `base_cia_*.csv`：LGC 重训权重在 CIA 的跨域结果，不能称 CIA 域内训练。
- `E20_*.csv`：20 种推理变体和不同 lambda 的探索；不是外部方法排行榜。
- `cache_base_val/`、`cache_base_test/`：分别 120 个预测缓存，约合 901 MiB，用于指标复核与消融，保留。
- `mini_*`、`smoke_*`、`synth_*`：调试输出，不进科学主表。

旧 RMSE/MAE 在 [-1,1] 域；部分汇总再除 2。PSNR 锁数时重复转换、SAM/SSIM 计算域、ERGAS 比例等问题见 [审计](../../docs/PROJECT_AUDIT.md)。请从原始预测用新指标重算，不把新旧列混合。

新结果统一写入 `benchmark_v1/<run_id>/`，每次绑定 protocol_id、metric_version、数据与权重哈希。当前没有生成新的正式 SOTA 排名。
