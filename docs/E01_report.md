# 《V4-P0 项目与 EEG 数据审计报告》

实验编号：E01。审计日期：2026-11-23。仓库提交：`68ee6a5ddaad8e1b4d8bd6bb99d4e613e2bed928`。状态：**部分完成**。本报告只使用本地代码、配置、历史结果文件，以及一次 sub-08 真实测试 EEG 小批次推理。定量记录见 [`results.csv`](../expresult/E01/results.csv)，运行配置和命令见同目录 JSON。没有训练或扩散采样。

## 1. 原模型实现与复用性

| 模块 | 实际输入→输出 | 训练或保存方式 | 代码位置 | V4 复用判断 |
| --- | --- | --- | --- | --- |
| OpenCLIP RN50 | 图像→1024 维归一化视觉特征 | 冻结；图像特征按路径缓存；视觉权重不属于 EEG checkpoint | [`base/data_eeg.py`](../base/data_eeg.py)、[`main.py`](../main.py) | 可作条件语义编码，须固定权重与缓存版本 |
| EEGProjectLayer | 默认 17 通道×250 点→1024 维特征 | 对比学习；`brain.*` 权重保存在 Lightning checkpoint | [`base/eeg_backbone.py`](../base/eeg_backbone.py)、[`main.py`](../main.py) | 可直接提取特征；没有时序解码能力 |
| 个体化 UBP | 图像→三档模糊图像特征；样本相似度→下轮档位 | 运行时按被试累计相似度，以均值±1.96 标准差定档；普通 Python/NumPy 状态未在 checkpoint 中恢复 | [`main.py`](../main.py)、[`base/data_eeg.py`](../base/data_eeg.py)、[`base/inpating_data.py`](../base/inpating_data.py) | 模糊及条件逻辑可借用；恢复训练与跨被试定义需修正 |
| 条件扩散 | 1024 维图像特征为条件，1024 维 EEG **特征**为生成目标 | 1000 个 DDPM 训练步，噪声预测 MSE；配置为 100 采样步、CFG 5.0、条件丢弃 0.1 | [`base/diffusion.py`](../base/diffusion.py)、[`configs/eeg/ubp.yaml`](../configs/eeg/ubp.yaml) | 可作特征基线，不能直接生成多通道 EEG 时序 |
| 两阶段训练 | 阶段一对比对齐；阶段二冻结 Encoder 训练扩散 | 零起始 epoch 0–29 与 30–229；`--joint_training` 是消融 | [`main.py`](../main.py) | 训练框架可参考；V4 时序目标需重新设计 |

默认数据加载器设置 `train_avg: True`、`test_avg: True`，因此旧训练和评估输入是每张图像的重复试次均值，尽管 `.pt` 文件仍保存独立试次。[`base/data_eeg.py`](../base/data_eeg.py) 可在关闭平均时展开试次。README 对 1024 维共享空间、两阶段和特征扩散的描述与当前代码大体一致；把生成输出称作“EEG”容易误读为波形。联合训练分支直接相加两项损失，配置里的 `lambda_gen: 0.5` 未被使用。当前非生成测试计算 EEG→图像排名，并未单独输出 README 所述的转置图像→EEG 检索分数。代码是当前提交；历史 checkpoint 的确切代码版本未记录，不能据当前实现完全追认其训练过程。

## 2. EEG 结构与独立试次

`../data/things-eeg/Preprocessed_data_250Hz_whiten` 下有 sub-01 至 sub-10，每人 `train.pt` 与 `test.pt` 均存在。仅加载 sub-08 的 `test.pt`：EEG 为 **[200 图像, 80 试次, 63 通道, 250 点]**，`float16`；`ch_names` 有 63 项。图像 0 的试次 0 与 1 平均绝对差为 **1.16803968 白化单位**，确认不是重复保存的同一个均值。配置选择其中 17 个后部通道。测试文件 `times` 数组有 300 点、相邻步长中位数 0.004 秒，而 EEG 数组只有 250 点：预处理代码在保存时截取最后 250 点，却保留原 300 点的 `times` 元数据。后续时序建模须按截取规则修正时间轴，不可直接用完整 `times` 对齐 EEG。

[`preprocess/process_eeg_whiten.py`](../preprocess/process_eeg_whiten.py) 指定四个 session、250 Hz 重采样、-0.2 至 1 秒分段、基线校正及使用训练分区协方差的 MVNN 白化；每 session 测试取 20 次、训练取 2 次，随后合并。训练 `.pt` 每人约 2.107 GB；本次仅核实文件存在及大小，**没有加载或独立验证其内部形状/试次**。本地数据目录未见脚本要求的 `Raw_data`，故无法逐原始事件验证预处理和试次选择。现有测试 `.pt` 足以证明可用的独立多通道预处理时序，但它是白化且截段的数据，不等同原始 EEG。

## 3. EEG—图像—受试者配对

测试文件含 `img`、`label`、`session`、`ch_names` 和 EEG 同位置索引；受试者由文件路径给出，试次由第二轴给出。分层抽查 sub-08 的 `(图像,试次)=(0,0),(0,1),(1,0),(199,79)`，四条均有标签及 session，四个路径均能在 `../data/things-eeg/Image_set_Resize` 找到图像文件。两条图像 0 的试次共享刺激图像但 EEG 波形不同。精简索引见 [`pair_samples.json`](../expresult/E01/pair_samples.json)。这支持**预处理文件层面**的 EEG—图像—受试者—试次可追溯性；未对十位被试全量索引或原始事件进行核对，不能声称原始采集事件配对已完全证明。

## 4. 原 Encoder checkpoint 与真实推理

使用 `exp/eeg_intra-subject_ubp_EEGProjectLayer_RN50/sub-08_seed0_genFalse/checkpoints/last.ckpt`，其记录的零起始 epoch 为 49。只提取 `brain.*` 权重，对按历史配置构造的 `EEGProjectLayer` 严格加载成功，没有缺失或额外键。sub-08 真实测试 EEG 的前两张图像各 80 试次按旧评估配置取均值并选 17 通道，实际输入 `[2,17,250]`，输出 `[2,1024]`。CPU、`eval()`、无梯度重复推理的最大绝对差为 **0.0**。1024 维是 Encoder 的投影特征，也是 RN50 对齐空间与扩散目标维数，不是 EEG 时间点或通道数。输入两条样本分别可追溯到 `pair_samples.json` 的图像索引 0、1；本次没有保存完整嵌入。

## 5. 历史协议与数值

[`base/data_eeg.py`](../base/data_eeg.py) 在被试内模式直接把测试集同时作为验证集；训练过程每轮观察测试数据，最终又在同一测试集评估。这是明确的评估隔离问题。当前非生成和生成 Top-1 都在每批候选内计算；默认测试批量 200 与测试图像数 200 相同，改批量会改变候选池。单正例的 `mAP` 实际等于平均倒数排名。历史文件未包含逐样本预测，故本次只能复算 JSON 汇总，无法逐例重算 Top-1 或排除所有泄漏。

十位被试种子 0 的已有 `test_results.json` 算术均值：旧 `_seed0` **54.70%**，`_genFalse` **49.95%**，`_genTrue` **16.80%**。这些是不同命名组，不能混作一次完整受控实验。`sub-09_seed0_genTrue` 的结果为 **0.5%**，其 checkpoint 文件名为 `epoch=49-step=850.ckpt`，没有 229 epoch 文件；相对其他生成运行的完整训练计划，它是不完整结果。[`scripts/correlation_consistency_vs_performance.py`](../scripts/correlation_consistency_vs_performance.py) 把 sub-09 生成 Top-1 **70.5%** 写入硬编码表。将 70.5% 替换该 JSON 的 0.5%，十人均值恰为 **23.8%**，与 README 相同；本地现存完整生成 checkpoint 或逐样本预测不足以验证 sub-09 的 70.5%。高值也只是生成特征与图像特征在 200 候选中的匹配率，不能当作波形真实性指标。

README 另报解码 51.5%，与本地 `_genFalse` 的 49.95% 不同；54.7% 与旧 `_seed0` 文件均值一致，但旧文件的模型选择与指标方向无法完全追溯。仓库中未找到用户所指中文 V3.3 与英文稿原文，**无法逐表核对两稿统计差异**。这些差异需取得原稿、运行命令及逐样本预测后再定论，不把硬编码数字当作独立实验结果。

## 6. 问题、局限与下一阶段

V4 可以复用数据加载的索引思路、17 通道选择、已训练 EEG Encoder 的特征提取、冻结视觉条件及部分训练框架。时序生成必须另设 `[通道,时间]` 输出、合理的时间轴与试次级条件；现有扩散网络只生成 1024 维语义向量。开始下一阶段前，应优先修复 `times` 元数据，建立独立验证划分和受试者/图像/试次唯一索引，核对训练 `.pt` 的试次结构与原始事件，并补齐 sub-09 论文值的原始运行凭据。历史性能只能作为待核验的特征检索参考。

本次新增文件总量远低于 50 MB；`figures/` 为空，因为没有需要以图形呈现的额外真实数据结论。所有波形、checkpoint、图像与旧结果均未改动。
