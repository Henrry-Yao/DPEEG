# 《E06 EEG 数据与预处理协议报告》

**活动路线：先前 DPEEG / THINGS-EEG2 本地预处理数据。** 已在 sub-08 上验证真实单试次 `[63,250]` 读取、图像路径与 E04 划分配对、通道和时间轴；表征为 `legacy_whitened_exploratory`。**严格 Train-only 上游白化、物理电压及论文级独立性未完成。** 先前 BDF 元数据研究已停止作为当前路线，原始结果保存在 [`bdf_historical`](../expresult/E06/bdf_historical/) 和未改动的 [`eeg_pipeline/v4.py`](../eeg_pipeline/v4.py)；不把 BDF 标记改成已验证。

## 1. 数据源及真实接口

本地 DPEEG 使用 `../data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/train.pt`。本次直接读取其 EEG 为 **[16,540 刺激,4 试次,63 电极,250 时间点]**、`float16`；旧 PT 的 `ch_names` 定义通道顺序，和历史 V3.3 一致。信号已做 MVNN 白化，数值单位为**无量纲白化单位**。保存的 250 点对应文件内 300 点 `times` 的末 250 点，核对后为 **0.000–0.996 秒，间隔 0.004 秒、250 Hz**。两个同图像试次数值不同、抽样有限值检查通过。此为真实的**已预处理**时序 EEG，不等于原始电压 EEG，也不能逆推出 µV。

新增 [`eeg_pipeline/dpeeg.py`](../eeg_pipeline/dpeeg.py) 为 E06 活动入口，复用已通过 E08 小批次、训练及评价的 [`legacy_whitened_exploratory.py`](../eeg_pipeline/legacy_whitened_exploratory.py)。接口返回单试次 `eeg [C,250]`、`image_index`、`trial_index`、`session`、`image_path`，并暴露 `channel_names`、裁正的 `times`、`representation` 和 `unit`。构造时校验 E04 清单 SHA256、16,540 个索引及每个图像路径的一致性；通道名可显式选取和排序，实际运行验证 V3.3 指定的 17 通道视图为 `[17,250]`。**Holdout 默认拒绝**，只有明确 `allow_exploratory_holdout=True` 才可读取，并始终保留探索性标签。未修改 E06 旧 BDF 接口的 `verified_bdf_event` 要求。

本地数据目录只找到 10 名受试者的 `Preprocessed_data_250Hz_whiten`、图像集和视觉特征缓存，**未找到未白化 PT 或 `Raw_data` 原始 NPY**。本路线不下载 BDF，也不复制 EEG 数据。E06 新检查只加载可信本地 sub-08 `train.pt`；`test.pt` 未用于本轮固定划分或训练。

## 2. 固定划分、预处理与局限

沿用 E04 的 [`split_manifest.csv`](../expresult/E04/split_manifest.csv)，SHA256 为 `0825f897f64bde8f9a06fdc559b3d2183ca3443e1dcf22cc63408e73c3b71026`；Train/Val/Holdout 各 **11,578/2,481/2,481** 刺激，对应各 **46,312/9,924/9,924** 个单试次，刺激索引互不交叠。sub-08 PT 的 SHA256 为 `c5997c48df5e1ef976066f63f6d13dc8ed9babaabe8d75a8f2d8592770c018b3`，与 E04 文件审计一致。新模型、R0 均值、潜变量与 Ridge 的可拟合参数都只从 E04 Train 更新；Val 用于选择，Holdout 在配置冻结后仅作一次探索性评价。

**独立性限制不可因更换数据接口而消失。** 现有 PT 已在 E04 划分前做 session MVNN。如果它由当前 [`process_eeg_whiten.py`](../preprocess/process_eeg_whiten.py) 生成，上游白化矩阵包含之后被分到 Val/Holdout 的训练刺激统计；PT 又缺实际白化矩阵及完整生成来源。即使之后再只用 Train 拟合均值、标准差或 PCA，也不能恢复上游 Train-only 隔离。本接口明确 `strict_independence=false`，不能将 E08 Holdout 称为严格独立、也不能把 PSD/空间协方差白化单位指标写成物理生理保真度。

若未来要达到论文级独立协议，应取得**DPEEG 原项目对应的未白化单试次或可核验原始 NPY及处理 provenance**，按已固定刺激划分只用 Train 重建每 session 的 MVNN、标准化及其他拟合参数，并锁定原始试次到本地图像路径的映射。当前用户路线排除 BDF；上述未白化 DPEEG 数据是独立性修复所需来源，而不是要求转回 BDF。

## 3. 本次验证与 E08 衔接

[`dpeeg_processed_20261124`](../expresult/E06/dpeeg_processed_20261124/) 保存真实数据接口检查的 `results.csv`、`summary.json`、`config.json`、`run_info.json` 与日志。完成：E04 哈希、Train/Val 分离、`[63,250]`、通道名顺序、时间轴、无量纲单位、重复试次不同、样本有限值、Holdout 显式门槛和 PT 源文件哈希。所有合格项均来自本轮实际运行；`upstream_train_only_mvnn` 明确为**不可验证**。E06 顶层同名 JSON/CSV 已切换到当前活动路线；原 BDF 版本事先复制到 `bdf_historical/`，其事件和通道元数据只是历史探索记录。

E08 已通过该来源完成真实 EEG 小批次和 Train/Val 探索训练，并在冻结配置后完成一次显式标注的探索性 Holdout 评价，见 [E08 报告](E08_report.md)。这解决了“当前是否有可运行 63×250 单试次接口”的工程问题；**未解决上游白化泄漏或物理单位恢复**。
