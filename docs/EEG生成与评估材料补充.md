# EEG 生成与评估材料补充

> 核对日期：2026 年 11 月 26 日。材料来自原仓库 `Uncertainty-aware-Blur-Prior-main` 的代码、现有历史检查点/JSON/TensorBoard 日志，以及 `sub-08` 的预处理 EEG。未重新训练模型。

## 1. 模型代码与输出对象

**当前仓库没有从图像生成原始 EEG 波形的模型。** [`base/diffusion.py`](../base/diffusion.py) 的 `DiffusionModel` 接收 1024 维图像特征，训练目标是 [`EEGProjectLayer`](../base/eeg_backbone.py) 输出的 1024 维 EEG **嵌入**，采样结果仍是 1024 维向量，不是 `[通道, 时间]` 信号。相关训练、推理和评估分别在 [`main.py`](../main.py) 的 `training_step`、`test_step`、`on_test_epoch_end`；数据变换在 [`base/data_eeg.py`](../base/data_eeg.py)。[`preprocess/process_eeg_whiten.py`](../preprocess/process_eeg_whiten.py) 处理真实 EEG，并不生成 EEG。

旁边的 `DPEEG-Cycle` worktree 主要在嵌入空间训练 EEG→视觉映射、做检索或图像解码；这些也不是 Oz 通道电压波形生成器。因此目前没有可提供的“原始 EEG 生成模型 + 对应波形训练/评估代码”。若要做波形层面比较，须先明确并训练一个从图像/生成嵌入到 `[17,250]`（或 `[63,250]`）EEG 的解码模型，并在未参与选择的刺激上验证。

## 2. 当前评估指标与具体数字

现有生成式 Top-1/Top-5 是**生成 EEG 嵌入检索同一批 CLIP 图像特征**的排名；`gen_eeg_cosine_sim` 是生成嵌入与配对真实 EEG 嵌入的平均余弦；`gen_eeg_off_diag_sim` 是与非配对 EEG 嵌入的平均余弦。这些都不是原始 EEG 波形的 ERP、时域相关或频谱误差指标。

| 来源 | Top-1 | Top-5 | 其他数值 | 限制 |
| --- | ---: | ---: | --- | --- |
| `sub-08_seed0_genTrue/test_results.json` | 28.0% | 52.0% | mAP 0.4025；生成↔真实 EEG 嵌入余弦 0.1168；非配对余弦 0.0316；生成↔图像余弦 0.0891 | 历史生成式运行，检查点到 epoch 229；不是原始波形质量 |
| `sub-08_seed0_genFalse/test_results.json` | 57.5% | 84.5% | mAP 0.6977 | 不同的非生成运行；任务口径不同，不应把差值当作生成模型的单一失败率 |
| 十位 `genTrue` 历史 JSON 的算术平均 | 16.8% | — | — | `sub-09` 仅到 epoch 49，不能称为十位完整训练的最终均值 |
| 九位到 epoch 229 的 `genTrue` JSON 平均（排除 `sub-09`） | 18.61% | — | 配对生成↔真实 EEG 嵌入余弦均值约 0.1029；非配对均值约 0.0298 | 只描述九位已有旧运行；不能与 README 十位 23.8% 直接比较 |

因此这里的“效果不够有效”应具体表述为：**现有证据尚不能支持生成信号在波形层面逼近真实 ERP**；当前指标只覆盖嵌入与图像检索。绝对性能是否合格还需要预先指定评价任务和基线，不能单由 0.1168 的余弦值判定。

## 3. Oz 通道的四图像参考图

![sub-08 Oz 真实 EEG 的 80 次平均与两个 40 次分半均值](sub08_Oz_real_ERP_split_half.png)

图使用 `sub-08/test.pt` 的测试刺激索引 0、50、100、150，Oz 为完整 63 通道顺序中的索引 61。黑线是各刺激真实 EEG 的 80 次平均；蓝/橙线分别是前 40 次与后 40 次平均，用来显示真实试次间波动。纵轴为 **MVNN 白化后的任意单位**，不能标为 µV。**图中没有生成曲线**：现有扩散模型没有输出 Oz 波形，强行叠加一个推断波形会造成误导。

## 4. `times` 字段与实际时间窗

对 `../data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/test.pt` 的只读检查结果：

| 项目 | 实测值 |
| --- | --- |
| `eeg` 形状 | `(200, 80, 63, 250)` |
| `times` 长度和范围 | 300 点，−0.200 至 0.996 秒，间隔 0.004 秒 |
| 与保存的 250 点 EEG 对齐的时间 | `times[-250:]`，**0.000 至 0.996 秒** |

[`preprocess/process_eeg_whiten.py`](../preprocess/process_eeg_whiten.py) 保存了原 epoch 的完整 `times`，却仅把 EEG 数组的最后 250 个采样点写入 `.pt`。所以 **`times` 字段包含刺激前 200 ms，但当前 EEG 数组和模型输入不包含刺激前时段**。画图和时域分析应使用 `times[-eeg.shape[-1]:]`，不能把整个 `times` 直接配给 250 点波形。

## 5. 第一阶段结束时的编码器 Top-1

`sub-08_seed0_genTrue` 的 TensorBoard 事件中，零起始 **epoch 29（第 30 个 epoch）**、global step 509 的 `val_top1_acc` 为 **0.535，即 53.5%**。这是阶段一结束时，EEG 编码器→图像的 200 候选 Top-1。原项目在被试内模式将测试集同时作为验证集，因此该日志数值确实基于测试刺激，但它是**当时记录的验证指标**，并非加载单独的 epoch 29 检查点后重新测试；该运行目录仅保留 epoch 229 的完整检查点。

## 证据文件

- [`main.py`](../main.py)、[`base/diffusion.py`](../base/diffusion.py)、[`base/eeg_backbone.py`](../base/eeg_backbone.py)、[`base/data_eeg.py`](../base/data_eeg.py)、[`preprocess/process_eeg_whiten.py`](../preprocess/process_eeg_whiten.py)
- `../exp/eeg_intra-subject_ubp_EEGProjectLayer_RN50/sub-08_seed0_genTrue/test_results.json` 及同目录的 TensorBoard 事件文件
- `../exp/eeg_intra-subject_ubp_EEGProjectLayer_RN50/sub-08_seed0_genFalse/test_results.json`
- `../../data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/test.pt`（仓库外大文件，仅用于核对形状、时间轴和绘图）
