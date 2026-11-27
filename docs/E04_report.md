# 《E04 严格隔离协议下的 EEG 特征可恢复性复验报告》

日期：2026-11-24。受试者：sub-08。**实验状态：未完成；预检阶段阻塞，Encoder/Decoder 均未训练，Holdout 未用于评价。** 本报告的定量值来自 [`results.csv`](../expresult/E04/results.csv)、[`summary.json`](../expresult/E04/summary.json) 和 [`split_manifest.csv`](../expresult/E04/split_manifest.csv)。

## 1. 严格隔离协议与阻塞证据

E04 计划仅从 `sub-08/train.pt` 按唯一刺激图像路径划分 Train/Val/Holdout，种子 20261124、比例 70/15/15，冻结 Holdout 后从头训练原架构 EEG Encoder，再训练 Decoder。预检确认 `train.pt` 为 `[16540 图像,4 试次,63 通道,250 点]`；16,540 个刺激路径均唯一，同一图像的四个路径和标签一致。文件名 basename 也均唯一；未对全部图像内容做哈希，**不能据此排除不同路径下内容相同的别名**。抽样三张路径均可找到图像文件。

划分清单已在任何训练前固定：Train **11,578**、Val **2,481**、Holdout **2,481** 张刺激，同一刺激四试次归属同一集合。[`run_info.json`](../expresult/E04/run_info.json) 保存 `train.pt`、旧视觉缓存及划分清单的 SHA256；清单 SHA256 为 `0825f897f64bde8f9a06fdc559b3d2183ca3443e1dcf22cc63408e73c3b71026`。这是**准备好的索引划分，不是已经完成的严格独立 EEG 数据集**。

关键阻塞来自 [`preprocess/process_eeg_whiten.py`](../preprocess/process_eeg_whiten.py)：`mvnn()` 对每个 session 的所有训练图像条件求协方差平均 `sigma_part[1]`，由其计算白化矩阵，再生成现有的 `train.pt`。E04 的 Holdout 是在该文件生成后才划出的，因此拟议 Holdout 在其所属 session 中已影响白化统计量。即使新 Encoder 从零初始化，使用该文件训练仍不能宣称 Holdout 在**所有拟合型预处理**上严格隔离。当前数据目录未见原始 `Raw_data`、未白化训练文件或可核验的白化矩阵，无法用 Train-only 统计重新处理并证明恢复了隔离。按用户预设的停止条件，本次**没有运行小批次训练、正式训练或最终评价**。

这项问题不同于 E03 所指出的旧 Encoder 曾用旧测试集作验证。E04 不会加载旧 EEG Encoder 权重，也禁止使用旧 `test.pt`；但它仍需要一份划分前、可按 Train-only 统计处理的 EEG 来源。仅对现有已白化 `train.pt` 再做标准化或 PCA，不能抹除上游白化矩阵已使用 Holdout EEG 的事实。

## 2. 原模型及视觉缓存审计

[`base/eeg_backbone.py`](../base/eeg_backbone.py) 的 `EEGProjectLayer` 将选定 17 通道×250 点展平，经线性层、残差 GELU/线性/Dropout 和 LayerNorm 输出 1024 维。原被试内 EEG 加载器默认先对四试次取均值；[`main.py`](../main.py) 用 EEG/图像双向对比损失训练 Encoder。原 `genFalse` 路径按训练损失 early stopping，checkpoint 保存 `last`；旧代码还把测试集作为每轮验证集，故其权重不适合作 E04 的严格独立起点。E04 没有加载旧 EEG 权重或优化器。

已有 `Image_feature/FoveaBlur/..._train.pt` 包含 `low/medium/high/avg` 四档，均覆盖 16,540 条训练刺激路径，抽样特征维度为 1024。[`base/data_eeg.py`](../base/data_eeg.py) 的实现使用冻结 OpenCLIP 图像编码器构建缓存，未显示 EEG 相关适配器参与；但旧缓存缺少完整生成命令、Git 和视觉权重哈希，**缓存本身的来源尚不能独立证明**。在解决白化阻塞后，应核验或仅在内存中重算可信图像特征，不能把旧缓存的存在当成来源证明。

## 3. 预先固定的 Decoder 与评价口径

E02/E03 的代码已审计：PCA 作用于标准化后的 EEG **重建目标**，并非 1024 维输入；B0 是训练集平均 EEG，B1 是目标 PCA 64 维加 Ridge，B2 是目标 PCA 256 维加 Ridge。标准化、PCA 和 Ridge 必须仅在 E04 Train 上拟合，超参数只由 Val 选择。E02/E03 的 Pearson r、RMSE、2–30 Hz Welch PSD 误差、通道协方差余弦和同刺激试次残差指标可作为评价程序起点，但其历史数值**不属于 E04 结果**。

计划在封存 Holdout 上用同一真实单试次配对计算 B0/B1/B2、目标 PCA 投影参照，并做 100 次同刺激、优先同 session 的无自配对错配；按刺激 bootstrap。由于上游独立性预检失败，以上均**未执行**，`results.csv` 只包含真实完成的文件/索引/缓存/泄漏检查，不含任何重建指标。`figures/` 与 `checkpoints/` 为空是预期结果，不能误读为图表或模型遗漏。

## 4. 与 E02/E03 的可比性及 P1 路线

E02/E03 使用旧、已训练的 Encoder，并在独立 Decoder 划分上得到探索性恢复与试次错配优势；旧测试集曾用于 Encoder 验证。E04 原计划同时解决 Encoder 模型选择与 Decoder 评价的隔离，但预白化数据带来了更早的跨划分统计依赖。本次没有新模型或 Holdout 指标，不能把 E02/E03 数值迁移到 E04，也不能判断新 Encoder 的可恢复性。

**P1 里程碑：未通过严格隔离验收；路线暂缓。** 无 E04 证据支持进入 P3，也无足够证据建议转入 P2。恢复工作的最小前提是取得 sub-08 的原始或可验证的未白化单试次 EEG，依已保存清单仅用 Train 估计每 session 的 MVNN，固定预处理后才从头训练 Encoder 与 Decoder；同时核验视觉缓存来源和图像内容别名。若原始数据不可取得，应明确将 E04 记为阻塞，而非降低独立性标准。

## 5. 复核与资源

[`preflight.py`](../expresult/E04/preflight.py) 是本次唯一执行脚本，日志见 [`logs/preflight.log`](../expresult/E04/logs/preflight.log)。它只读取现有训练文件及旧视觉缓存用于索引和来源检查，生成小型清单、摘要和检查结果；未复制 EEG、保存嵌入或预测、修改历史文件，也未读取旧 `test.pt` 作 E04 评价。Git、环境、命令与 SHA256 见 `run_info.json`。新增产物远低于 50 MB。
