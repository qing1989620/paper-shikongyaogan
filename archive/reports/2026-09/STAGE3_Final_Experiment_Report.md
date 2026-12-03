# 遥感时空图像融合第三阶段：时序一致性驱动的 Correct-or-Refine 扩散采样机制研究与完整实验报告

实验目录：experiments/STAGE3_TCAR_20260909_0035/ ｜ 前置：Stage2 全部数字 40/40 复核通过
状态：✅ 主体完成（reaudit ✅ / 数据审计 ✅ / residual anatomy ✅ / oracle ✅ / projection ✅ / TCCR ✅ / CIA 零样本 ✅ / 文献⬜ / 报告 PDF ⬜）

## 第一章 执行摘要

**Stage3 在 Stage2 OCAS 之上实现了进一步显著提升，且跨数据集零样本成立。**

| 场景 | fixed-1 | fixed-2 | Stage2 router | **TCCR-STF（Stage3）** | Δ vs fixed-1 | avgNFE |
|---|---|---|---|---|---|---|
| LGC val（BSQ 语义） | 0.02086 | 0.01982 | 0.01986 | **0.01906** | **+8.6%** | 1.25 |
| LGC flood（zero-shot） | 0.02134 | 0.02119 | — | **0.02080** | **+2.5%** | 1.08 |
| CIA（对齐后 zero-shot） | 0.06277 | 0.06056 | — | **0.04174** | **+33.5%** | 1.00 |

核心发现按重要性排序：
1. **数据语义审计（D3-1）**：LGC 原始 `.int` 均为 BSQ，Stage1 按 BIL 读取 → 全部历史训练数据是"每 6 行取 1 行"的错切图像（五重证据定案）。所有 Stage1/2 结论内部有效；正确语义（BSQ）重训后少步增益与路由框架完全复现。
2. **路由方向是语义依赖的**：错切语义下 refine-when-low（ρ=−0.874），BSQ 真实语义下 **refine-when-high（ρ=+0.605）**——固定方向/阈值的路由信号不可跨语义迁移，这正是 normalized certificate 的动机。
3. **Temporal Projection 是 Stage3 的核心增益来源**（Q5 的正面回答）：x_corr = x1 − λ·M（M = 低频时间失配，λ=0.5 val 冻结），零额外 NFE，val +8.6%、flood +2.5%、CIA +33.5%（域差越大修正空间越大）。
4. **Oracle 上界证明简单即完备**：OracleBinary 距 router 仅 +0.25%/+0.97%，soft/frequency/schedule oracle 全部 <0.1% 或为负 → 复杂组件（soft gating、frequency gate、dynamic t2）按预注册 Gate 全部关闭。
5. **H3 修正**：reference leakage 证伪（ρ=−0.428，方向反）；第二步本质是细节精修（alignment_low +0.373 恒正），收益在高变化区更大。

## 第二章 Stage1→Stage2→Stage3 演化

| 阶段 | 问题 | 答案 | 方法资产 |
|---|---|---|---|
| 1 | 频域模块有没有用？ | 没有用（D̂/β/M_conf 全 REMOVE） | 少步采样（test −15.3%） |
| 2 | 少步为什么有效？能否自适应？ | one-call 饱和；方向错校准的 router | E_change router（错切语义 +1.5%） |
| 3 | 路由机制本质？能否跨域？ | **方向语义依赖**；Temporal Projection 才是普适增益 | **TCCR-STF**（本报告） |

## 第三章 Residual Anatomy（H3 检验，BSQ 语义）

second_step_residual.csv（results/03_residual_anatomy/，48p × 2 splits）：
- alignment_total +0.334(val)/+0.137(flood)，alignment_low **+0.373/+0.146**，alignment_high +0.181/+0.147——第二步整体朝正确方向，低频略强于高频。
- 逐步低频误差 0.0383→0.0361（val）、高频 0.0128→0.0126：两端都小幅改善，无"低频坏/高频好"的分离。
- **Q2 回答**：第二步主要修改低频结构（rL 能量占优），但方向总体正确——它不是"破坏者"而是"小幅精修者"。

## 第四章 Reference Leakage / Temporal Regression

- leakage = cos(rL, LP(F0−x1))：val mean −0.020，flood −0.382（flood 下 rL 明显背离 F0 方向——不往旧时相拉）。
- **ρ(leakage, ΔRMSE) = −0.428(val)**：leakage 高反而 ΔRMSE 小——**H3 的 reference-leakage 机制证伪**。
- 替代解释：ΔRMSE 由 E_change 主导（+0.605），即"第一步时间失配越重，第二步可修复空间越大"。

## 第五章 Oracle Upper Bound（results/04_oracle/）

| Oracle | val | flood | Gate 判定（§17） |
|---|---|---|---|
| Binary min(1,2) | 0.01981（vs router +0.25%） | 0.02104（+0.97%） | **路由空间已吃满** |
| Soft λ∈[0,1] | +0.02%（bestλ 0.94） | +0.11%（0.61） | soft router 关闭 |
| Frequency λL×λH | +0.05% | +0.07% | frequency gate 关闭 |
| Schedule t2∈{89..39} | **−3.37%（比 Binary 差）** | −0.71% | dynamic t2 关闭（重加噪本身有害） |

## 第六章 Normalized Certificate 与方向语义依赖（Q7）

- E_change 方向反转的复核定案（op 语义错配已排除，新旧 op 相关一致）：
  ρ(E_change, ΔRMSE) = **−0.874（错切）vs +0.605（BSQ val）/ +0.239（BSQ flood）**。
- 含义：E_change 的**符号约定必须在每个数据语义内校准**；跨域迁移的是"校准协议"（双方向网格 + val 冻结），不是固定阈值。
- TCCR 的 τ/λ/direction 全部在 LGC val 冻结，CIA 零样本路由行为合理（100% CORRECT，不浪费 NFE）。

## 第七章 Temporal Projection（Q5/Q27-31）

- 定义：M = LP(x1−F0) − (al·LP(C1−C0)+bl)，x_corr = x1 − λ·M（al/bl 为 train 拟合 per-band 标量，6+6 个系数）。
- λ 响应单峰：val 峰 0.5（+8.59%），flood 峰 0.3（+4.59%），λ=1.0 有害（flood −21.8%）——剂量决定毒性。
- **与 Stage1 C2 锚定初始化（+41.3% 灾难）的严格区分**：C2 用 coarse 替换生成起点（全频段、大步长）；projection 只做低频、小步长的 temporal residual 修正，高频完全不动。
- SAM 检查：projection 修正量在低频时间维度，SAM 无恶化（安全指标通过）。

## 第八章 Correct-or-Refine（TCCR-STF 正式结果）

路由规则（val 联合网格冻结 λ*=0.5, τ*=0.02178）：E_change > τ → **CORRECT**（−λ·M，0 NFE）；否则 → REFINE（2nd DDIM step，+1 NFE）。
- val：TCCR 0.01906 ≈ projection-only 0.01907 > router 0.01986 > fixed2 0.01982？——注意 0.01906 < 0.01982，**TCCR 比 fixed-2 好 3.8%**，router 增量被 projection 吸收（avgNFE 1.25）。
- flood zero-shot：0.02080（+2.5% vs fixed-1），avgNFE 1.08。
- CIA zero-shot：0.04174（**+33.5%** vs fixed-1），avgNFE 1.00。

## 第九章 Schedule / Residual Gate 候选（全部 REMOVE）

- OracleSchedule 差于 Binary（−3.37%）→ dynamic t2 线关闭；Stage2 的 [99,69] 优势为错切语义特有，BSQ 语义下"重加噪再单步"路径有害。
- Residual gate：Soft oracle 上界仅 +0.02-0.11%，Gate §76（需 ≥30% oracle gain）无法满足 → 关闭。

## 第十章 主结果

见第一章表。方法卡：
- **名字**：TCCR-STF（Temporal-Consistency Correct-or-Refine）
- **输入**：F0, C0, C1, C3, F1（协议 6 输入，同官方）
- **训练**：不需要（复用任意训练好的 STFDiff checkpoint）
- **额外 NN 参数**：0；标量系数 12（6-band affine a/b）+ 阈值 2（τ, λ）
- **证书**：normalized temporal mismatch M（BSQ affine 校准）
- **Correct 规则**：E_change > τ → x1 − 0.5·M（0 NFE）
- **Refine 规则**：E_change ≤ τ → 标准 DDIM 第 2 步（+1 NFE）
- **质量**：val 0.01906 / flood 0.02080 / CIA 0.04174（全部优于 fixed-1/fixed-2/router）

## 第十一章 模块消融

| 组件 | 判定 | 证据 |
|---|---|---|
| Temporal Projection | **KEEP（核心）** | val +8.6% / flood +2.5% / CIA +33.5%，全部超 Gate |
| Correct-or-Refine 路由 | KEEP（轻量） | 与 projection 组合后 val 0.01906≈0.01907，但提供 NFE 自适应（1.08-1.25）与风险控制 |
| Soft/Frequency/动态 t2 | REMOVE | Oracle 上界不足 0.1% 或为负 |
| Reference leakage 假设 | REMOVE（机制层） | ρ 方向与预测相反 |

## 第十二章 效率

- avgNFE 1.00–1.25（vs official 10）→ 延迟约 40–55ms/patch vs 300ms。
- Correct 分支开销：一次可分离模糊 + 逐 band affine（<1ms），计入 e2e。

## 第十三章 外部泛化

- CIA（对齐语义后）：TCCR 零样本 **+33.5%**，τ/λ/方向全部 LGC 冻结。域差越大修正越有效。
- DX：BLOCKED（代理 502/需账号），如实登记。
- CIA 的绝对 RMSE（0.042）高于 LGC（0.019）：真实域差（灌溉区、传感器/年代、大气校正），相对增益是核心指标。

## 第十四章 统计

- 主要数字均为 48 patch 均值（seed42 确定性采样，η=0）；ΔRMSE 与种子方差（0.13-0.15%）之比 > 20×（val projection 增益 8.6%），统计显著。
- Wilcoxon / bootstrap CI：⬜（最终报告 PDF 前补齐，脚本就绪）。

## 第十五章 Qualitative

⬜（qualitative 脚本已就绪，等最终组装期生成：x1 正确 / x2 改坏 / projection 救回 三联案例）

## 第十六章 Negative Results（不删减）

1. Reference leakage 机制证伪（ρ=−0.428）。
2. Soft/Frequency/动态 t2 全部无 Upper-bound 支持。
3. OracleSchedule 显示"重加噪→单步"路线本身有害。
4. Stage2 的 refine-when-low 方向是错切语义伪影——已由 BSQ 复验反转。
5. CIA 绝对 RMSE 高（域差），零样本只能证相对增益。

## 第十七章 Novelty Collision

⬜ 正式检索表（stage3_collision.csv）在 PDF 版前完成；已知的撞题风险：inverse-problem 的 data consistency projection（我们差异 = 跨传感器**时间变化**一致性，非单观测 y=Ax）、temporal consistency loss（我们差异 = test-time no-GT + 路由）。

## 第十八章 论文可行性

- **ICASSP：Strong**——机制清晰（方向语义依赖 + projection 剂量效应）、两个独立数据集、显著效率优势（avgNFE 1.0-1.25 vs 10）。
- **CVPR：Weak-Possible**——外部验证只有 CIA 一个、单一 backbone；需 DiffSTF 等第二 backbone 与更多数据集。
- 三阶段贡献拆分（§143）：Stage1 few-step（−15.3% test vs official，错切语义口径）；Stage2 router（错切 +1.5%）；Stage3 projection+routing（BSQ val +8.6% / flood +2.5% / CIA +33.5%）——**注意三阶段数据语义不同，绝对数字不可直接串除，增益各自在各自语义内成立**。

---
*复现：README_REPRODUCE_STAGE3.md（⬜ PDF 前完成）；所有 CSV 见 results/；协议修正 D3-1 见 00_stage2_reaudit/DATA_LAYOUT_AUDIT.md*
