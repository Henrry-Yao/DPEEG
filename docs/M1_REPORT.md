# M1｜DPEEG V4.0 正式模型开发与端到端训练记录

**状态（2026-11-27）：代码、三种子训练、端到端推理、评价和可视化已实际运行；预设 G0 未通过，G1 未通过。因此本轮模型是保留的失败/诊断候选，不能宣称正式生成质量验收完成。**

## 1. 数据、独立性及历史依据

- 使用 THINGS-EEG2 `sub-08` 的既有 `63×250`、每刺激四试次白化 EEG。E04 固定划分为 Train 11,578、Val 2,481、Holdout 2,481 个刺激。M1 训练和选型没有读取 Holdout 或历史测试信号。
- 上游 session MVNN 在 E04 划分前执行，数据是无量纲白化信号；新的 Train-only 潜变量标准化不能修复上游独立性。所有结果仅为探索性，不是微伏级生理评价。详见 `docs/E04_report.md`、`docs/E06_report.md`。
- E08 线性 Z1 `[64,63]` 重建优于当时的时空 Z1；E09/E10 记录了旧采样失稳和条件失效；E11–E13 显示视觉可预测信息很弱。M1 复用 E08 线性 AE 权重，并保留 E09 等历史结果。
- RN50 (`openai`) + `FoveaBlur(224,224,51,'exp',system_g=3)` + CLIP 归一化来自 E12 重新提取的 Train/Val 特征。逐图路径 SHA 配对校验；独立单图像提取与 E12 缓存的特征余弦相似度为 0.9999995，最大绝对差 0.000137（fp16 缓存）。

## 2. 代码与模型

修改 `main.py`：出现 `--mode` 时调用正式 V4 入口；不带 `--mode` 仍调用旧 V3.3 `main()`。新增：

| 文件 | 作用 |
| --- | --- |
| `models/v4_formal.py` | E08 兼容线性 AE、图像/时间/条件均值注入的 FiLM 去噪网络、同一余弦时间表的训练加噪与确定性 DDIM 采样 |
| `eeg_pipeline/v4_system.py` | E04 数据和图像配对校验、AE/扩散训练与恢复、图像推理、回归基线、评价、绘图 |
| `eeg_pipeline/v4_metrics.py` | RMSE、MSE、逐通道时域 Pearson、2–30 Hz log10 PSD MAE、空间协方差余弦和相对 Train-mean R² |
| `configs/eeg/v4.yaml` | 原始残差 x0 扩散配置 |
| `configs/eeg/v4_spatial.yaml` | 额外空间协方差辅助损失（权重 0.2）的独立修复对照 |
| `configs/eeg/v4_ae_refit.yaml`、`configs/eeg/v4_ae_smoke.yaml` | AE 重训及入口烟测对照配置 |

图像 RN50 特征经 Train-only Ridge 预测刺激均值潜变量；扩散以图像特征和该均值为条件，学习单试次残差潜变量的 `x0`。残差和条件均值均只按 Train 估计均值/标准差。解码前做反标准化并加回图像预测均值，输出 `63×250`。推理只接收图像、受试者和随机种子，不读取 EEG。采样为训练同源 64 步余弦 alpha 表上的 32 步 DDIM，终端 alpha 下限 0.001，**没有截断 x0 或事后修改波形**；代表性时间步原始 x0 幅度存于 `sampling_trace_seed20261124.json`。

逐步诊断另存 `timestep_diagnostics_seed20261124.json`：包含全部 64 个前向时间步的 x0/预测噪声误差、全部 32 个反向时间步的 x0/噪声/状态幅度。固定 8 个 Val 刺激首试次的真实潜变量绝对值 99 分位为 **3.38**，生成 Decoder 输入为 **1.83**，提示生成潜变量偏收缩；终端 alpha=0.001 时的 x0 MSE 为 **1.228**。低噪声步的反推噪声误差放大，不能从噪声 MSE 单独判断生成成功。

相对于 V3.3，V4 新增显式 EEG Autoencoder、潜变量扩散生成、图像条件均值、Train-only 潜变量统计以及同噪声条件对照。旧代码、入口及 E01–E13 结果未覆盖。

## 3. 实际训练与资源

- 硬件为 RTX 4060 Laptop GPU（8,188 MiB），PyTorch 2.4.1。实际 GPU 峰值显存未记录，不虚构该数字。
- AE：正式候选复用 E08 `Linear-Z1_best.pt`，写入 `expresult/M1/sub-08/ae.pt`；另从头在相同 Train/Val 上训练线性 AE 7 轮，早停。相同前 256 个 Val 刺激的四试次比较：复用/重训 RMSE **0.54857/0.54803**，Pearson **0.74284/0.74291**，PSD 误差 **0.36778/0.36870**，空间余弦 **0.90093/0.90105**。差异很小，因此保持复用权重，未仅为这点差异重训生成链路。单轮训练入口烟测也保存。
- 原损失扩散：三个种子 `20261124/25/26`，每种子 24 轮、每轮每刺激随机选一个 Train 试次，batch 128，AMP，AdamW；内部训练计时合计约 **165 秒**（不含数据加载、特征与 Ridge 准备、评价、绘图）。按固定 64 个 Val 刺激的四次采样平均 EEG RMSE 选最佳轮；三个最优值 **0.68783/0.71914/0.69379**。
- 空间辅助对照：三个相同种子，早停在 **18/20/16** 轮；内部训练计时约 **188 秒**；对应最优 Val RMSE **0.66448/0.69828/0.68028**。空间损失在 float32 计算，首轮 AMP 半精度协方差溢出被发现并修复；未保留溢出的权重。全部历史曲线和最佳/最后 checkpoint 均保存。
- `expresult/M1` 总占用约 **215 MiB**（测量时）；没有复制完整原始 EEG。每个扩散最佳权重约 2.9 MiB；条件 Ridge/统计文件约 40.7 MiB。

## 4. 真实验证指标

固定 **256 个等距索引 Val 刺激**，每刺激四次生成取平均；正确/错配/无条件使用相同种子噪声。以下为 *刺激平均响应* 指标，不能当作单试次质量。完整单试次和多指标数值见两个 `metrics_val256.csv`。

| 损失/种子 | 正确 RMSE | 错配 RMSE | 无条件 RMSE | 正确 Pearson | 正确 R² vs Train-mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原损失 20261124 | 0.69910 | 0.70077 | 0.69565 | 0.07748 | -0.72955 |
| 原损失 20261125 | 0.73767 | 0.74085 | 0.72707 | 0.06612 | -0.93095 |
| 原损失 20261126 | 0.69537 | 0.69865 | 0.67793 | 0.06999 | -0.71272 |
| 空间辅助 20261124 | 0.66866 | 0.67269 | 0.67173 | 0.08957 | -0.58080 |
| 空间辅助 20261125 | 0.70954 | 0.71372 | 0.68374 | 0.07474 | -0.78254 |
| 空间辅助 20261126 | 0.69130 | 0.69400 | 0.68370 | 0.08269 | -0.69234 |
| Train-mean | 0.53530 | — | — | 0.18207 | 0 |
| CLIP→EEG Ridge | 0.53479 | — | — | 0.18596 | 0.00183 |

空间辅助对照在三种子上略降低 RMSE，但三个种子都远差于均值和 Ridge。正确图像比错配有小幅收益，不足以支持实用条件生成；其中两个种子的无条件结果优于正确图像。空间辅助最优候选（种子 20261124）在 256 刺激上的 MSE **0.45096**、2–30 Hz PSD log10 MAE **1.21648**、逐刺激空间协方差余弦 **0.25165**。直接 Ridge 的相应指标为 **0.29008 / 1.83020 / 0.29579**；频谱误差较小并不抵消时域和条件失败。

## 5. G0/G1 验收和修复结果

验收用预先固定的 8 个 Val 索引 `0,35,70,105,140,175,210,245`，每图 8 次生成；图和数组均按此顺序保存。空间辅助最优候选的生成信号全部有限，绝对值 99 分位 **1.87672**（Train 参照 **3.36133**），标准差 **0.62602**（Train 方差 **1.20165**），跨种子重复方差 **0.24239**。相同种子重新加载产生逐值相同 EEG；更换种子的平均绝对波形差 **0.53338**。单图与双图批量入口分别实际输出 `(1,2,63,250)` 和 `(2,2,63,250)`。

**预设 G0：失败。** 有限值、幅度、方差、PSD、种子变化子项通过，但预设逐刺激空间协方差余弦门槛 0.5 未过：空间辅助候选固定 8 图刺激平均指标 **0.28356**。首次原损失模型为 **0.30976**。真实 EEG 经过 AE 编码解码的同类指标约 **0.93063**，说明主要瓶颈在生成潜变量，而非 AE 解码能力。空间辅助修复重训仍未解决该问题。

对相同固定图像的所有生成/真实试次合并后，空间协方差余弦为 **0.65737**；这是总体分布诊断，与预设的**逐刺激**指标不同，不能事后替换 G0 判据。**G1：失败。** 固定 8 图空间辅助候选刺激平均 RMSE：正确 **0.62552**、错配 **0.63128**、无条件 **0.60996**、Train-mean **0.51289**、CLIP Ridge **0.51161**。虽然正确优于错配，其余对照更优。

## 6. 文件、图表及复现

主要交付在 `expresult/M1/spatial_aux/sub-08/`：`ae.pt`、`conditioning.pt`、三种子 `diffusion_seed*_best.pt` 和 `_last.pt`、`metrics.csv`、`metrics_val256.csv`、`acceptance.json`、`fixed_val_eeg.npz`、`generated_seed0.npz`、`generated_seed7.npz`、采样 trace、训练历史及 `plots/`。原损失完整结果保存在 `expresult/M1/sub-08/`。图包括每张固定图的 7×9 全通道对照、纵向通道排列、Butterfly、PSD，以及八图汇总和训练/生成验证曲线；真值为四试次平均，生成图为八次生成平均，同图真值和预测使用相同时间轴、通道顺序与纵轴尺度，单位是**无量纲白化值**。

在项目根目录、已有 WSL Python 环境中：

```bash
python main.py --mode train_ae --config configs/eeg/v4_ae_refit.yaml --subject sub-08 --force_ae
python main.py --mode train_diffusion --config configs/eeg/v4.yaml --subject sub-08
python main.py --mode train_diffusion --config configs/eeg/v4_spatial.yaml --subject sub-08
python main.py --mode train --config configs/eeg/v4_spatial.yaml --subject sub-08
python main.py --mode evaluate --config configs/eeg/v4_spatial.yaml --subject sub-08
python main.py --mode evaluate_cohort --config configs/eeg/v4_spatial.yaml --subject sub-08
python main.py --mode diagnose --config configs/eeg/v4_spatial.yaml --subject sub-08
python main.py --mode generate --config configs/eeg/v4_spatial.yaml --subject sub-08 --image /absolute/image.jpg --seed 0 --draws 2
python main.py --mode generate_batch --config configs/eeg/v4_spatial.yaml --subject sub-08 --images_file expresult/M1/batch_example_images.txt --seed 7 --draws 2
python main.py --mode visualize --config configs/eeg/v4_spatial.yaml --subject sub-08
```

运行 `train_diffusion` 会从 `_last.pt` 恢复；从头复现需使用新的输出目录，保留既有失败记录。推理需可访问原 OpenCLIP RN50 权重及图像文件。生成文件中的模型权重本身不包含 RN50 权重，视觉特征来自 E12 的已核验缓存或同协议实时提取。

## 7. 未解决的问题

1. 严格预设 G0 空间门槛与 G1 条件收益均未达到，不能把这套权重当作已验收的高质量 Image-to-EEG 模型。
2. 同噪声正确/错配差距小，扩散的随机残差使刺激平均 RMSE 比简单回归更差；仅增加训练轮数或单独加入空间损失未解决。
3. 现有预白化 EEG 缺乏 E04 前 Train-only 白化独立性；正式论文验证需要新的独立预处理与未参与模型决策的评价数据。
4. 这里只完成单受试者 sub-08；若扩展到其他受试者，必须重新核验图像/EEG 配对、特征和受试者条件，并重新训练。
