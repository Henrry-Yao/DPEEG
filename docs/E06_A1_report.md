# E06-A1｜sub-08 原始 EEG 单 run 获取与验证补充报告

**决策：A，单 run 验证通过，可提出 A2 数据获取计划；E04 严格复验仍未就绪。** 本轮只处理 sub-08 / ses-01 / task-train / run-01，未获取其余 19 个 run，未训练任何模型。E06 原报告及其结果文件保持不变。本报告数值来自 [`metrics.json`](../expresult/E06/acquisition_sub08_ses01_run01/metrics.json) 与 [`results.csv`](../expresult/E06/acquisition_sub08_ses01_run01/results.csv)。

## 1. 实际获取与完整性

依据 [NEMAR nm000232 v1.1.1](https://www.nemar.org/dataset/nm000232?v=v1.1.1) 的[逐文件 manifest](https://data.nemar.org/nm000232/v1.1.1/manifest.json)，只下载该 run 的 BDF、events TSV/JSON、channels TSV、EEG JSON 五个文件到 [`raw/sub-08/ses-01/eeg/`](../expresult/E06/acquisition_sub08_ses01_run01/raw/sub-08/ses-01/eeg/)。实际合计 **247,047,784 字节**；BDF **246,723,008 字节**，SHA256 为 `4b5c25aebc335496d1b1e46bbc4ff9677567909d9f53672b9e1410f7f45252c6`，与官方清单一致。四个小型侧车亦按清单大小和 Git blob 校验值核对。每个文件的 URL、字节数与校验值见 [`acquired_files.json`](../expresult/E06/acquisition_sub08_ses01_run01/acquired_files.json)。下载前未找到本地同名 BDF；只保留一份正式原始文件。

WSL 文件系统下载前可用 **953,169,428,480 字节**。最终 A1 目录实测：原始 BDF 和侧车 **247,047,784 字节**，隔离安装的 MNE 及两个缺失依赖 **23,972,161 字节**，其余代码、索引、指标、日志和一张真实波形图约 **1,061,249 字节**，合计约 **272,081,194 字节**（报告另计）。没有保存完整 EEG 张量、额外波形库或模型权重。MNE 1.3.1 安装在 A1 专用 `deps/`，未修改原 `ubp` 环境。

## 2. 通道、单位、参考与时间轴

MNE 延迟打开 BDF，读得 **63 个 EEG 通道、1000 Hz、1,304,000 点**，`first_samp=0`，原始相对时间 **0–1303.999 秒**；通道名称及顺序与官方 channels TSV **63/63 完全一致**。channels TSV 的物理单位为 **V**；[`eeg_pipeline/v4.py`](../eeg_pipeline/v4.py) 在按需读取时转换为 **µV**。本轮一条真实 epoch 经过裁剪、显式 50 Hz notch、降采样及逐试次预刺激基线后为 **[63,300]**，时间 **−0.2–0.996 秒**；显式刺激后视图为 **[63,250]**，时间 **0–0.996 秒**。抽样 epoch 有限值比例 **1.0**，绝对幅度第 99 百分位 **22.43 µV**、最大值 **43.76 µV**。这些仅代表抽样试次，不是全 run 质量统计。[真实波形图](../expresult/E06/acquisition_sub08_ses01_run01/figures/real_epoch_channels.png) 展示 Fp1、Pz、Oz 三通道。

EEG JSON 标注在线参考为 **FCz**、接地 **AFz**，电源频率 **50 Hz**，硬件滤波约 **0.01–100 Hz**；channels TSV 列出 0.1–100 Hz 通道截频。FCz 同时出现在 63 通道列表，因此 BIDS 转换后的具体离线参考状态仍需进一步来源核查，不能仅凭 sidecar 推断其数值含义。本轮没有额外重参考。50 Hz notch 是显式可选处理，Q=30；在抽样 epoch 上，开启与关闭 notch 的平均绝对差为 **0.448 µV**。当前实现先裁剪、再重采样/滤波，未来正式预处理须评估边界效应及与原 V3.3 的一致性。连续刺激约 200 ms SOA，使 1 秒 epoch 包含相邻刺激响应，后续生理解释必须考虑重叠。

## 3. 事件、试次与 E04 固定划分

events TSV 有 **3,360** 行：**3,342 image** 和 **18 target**。BDF 有 **3,361** 个 annotations；前 3,360 个与 events 的类型及 onset 在 2 ms 容差内 **全部匹配**，无事件 sample/onset 不一致，也无事件超出 BDF 长度。额外一个 annotation 是末尾 **1303.36 秒、0.64 秒的 `BAD_ACQ_SKIP`**，不是图像试次。BIDS annotations 可能与 events TSV 来源相同，此项验证证明文件内部时间对齐，不能冒充独立硬件触发溯源。

3,342 个图像事件按官方 `tot_img_number` 与 E04 `image_index+1`、类别路径及原划分关联，保留每个事件独立复合 `trial_id`；Train **2,302**、Val **498**、Holdout **542**。18 个 target 不进入图像配对索引。本轮 [`pairing_manifest_verified.csv`](../expresult/E06/acquisition_sub08_ses01_run01/pairing_manifest_verified.csv) 标记该单 run 的 BDF/events/图像索引已在上述文件内部层面核对，同时保存预期 BDF SHA256。它不证明其余 run 或不同 session 的 E04 旧 PT 试次选择顺序。

## 4. 实际预处理与 Train-only 接口烟测

使用 E06 按需读取器的真实 BDF epoch；新增显式 `notch_hz=50` 选项，默认仍不启用。处理后物理、Train 标准化、Train-only MVNN 三种视图均在同一 Val 试次上得到有限的 **[63,300]** 数组；另一个 Holdout 试次可应用固定的 MVNN 矩阵。烟测仅从这个 run 选 **12 个 Train、2 个 Val、2 个 Holdout**；拟合函数实际读取 **12 Train、0 Val、0 Holdout**，按 12 个图像条件估计协方差，最小特征值约 **0.789**、正则化后条件数约 **3113**。这是接口与隔离逻辑验证，**不是生产级统计参数**，未保存为可供后续模型使用的正式白化矩阵。

完整 sub-08 的每 session MVNN、标准化、伪迹检查及 E04 全刺激覆盖尚未进行。一个 run 的同 session 拟合不能证明四 session 均有充分 Train 试次，也不能修复旧 `train.pt` 的预处理隔离风险。

## 5. 结论与下一阶段门槛

**A1 判定 A：单 run 原始数据管线可用，可提出 A2 计划。** 已验证一份官方 BDF 的哈希、通道、事件、单试次图像索引、真实 EEG epoch 和小规模 Train-only 拟合/应用。进入 A2 前应确认 FCz 参考及 BIDS 转换说明、确定正式滤波与重采样边界规则，并重新核算其余 run 对 E04 划分的必要覆盖和约 4.34 GiB 总预算。A2 必须另获用户批准；本轮未自动下载。E04 严格复验必须等所有必要 run 的事件配对与各 session Train-only 统计完成后再判断。
