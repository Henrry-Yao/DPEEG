# DPEEG V4.0：M1 冻结论文模型

[五阶段执行与复算记录](DPEEG_V4_M1_five_stage_execution.md)汇总权重恢复、成绩复算、固定配置、63 通道对照图及 sub-09 扩展准备情况。

## 当前主路线

`main.py --m1-mode` 是 M1 论文模型的正式入口。三阶段模型依次为冻结的 M1.2 时空 VAE、M1.3 ViT-L/14 图像到 EEG 潜变量 Mapper、M1.4 图像条件潜在残差扩散；M1.5 完成单图推理、1–80 次生成、评价与 63 通道可视化。Stage III 训练目标是冻结 VAE 编码的真实潜变量减去冻结 Mapper 的图像潜变量，包含 Mapper 的均值误差；推理恢复潜变量后由 VAE Decoder 生成 `[63,250]` EEG。网络以平均后的 768 维视觉条件及 Mapper 潜变量输入去噪器，没有 257 tokens 的交叉注意力。

M2 分支、实验和权重保留在本地，但 `main.py` 不再分发 `--m2-mode`。旧 `--mode` 和无模式的遗留入口仍在，指定 `--m1-mode` 才选择 M1 论文模型。命令行参数 `--candidate` 保留为已冻结权重的调用方式，不表示论文模型仅为工程候选。

## 精确权重与来源

机器可读清单：[候选配置](../configs/eeg/dpeeg_v4_m1_candidate.json)。本地核验记录 `expresult/M1_candidate/verification_final_v2.json` 包含六个权重与 16 个当前源文件的 SHA256；实验输出及权重未上传至 GitHub。已逐项核对 Mapper/VAE/ViT 的哈希绑定、扩散 checkpoint 的三种子、25 轮训练记录、1000 步线性噪声日程、112,964 参数，以及三个官方测试运行的 20 步 DDIM、`x0 ±3`、每图 80 次配置。

| 阶段 | 实际文件 | SHA256 前 16 位 |
| --- | --- | --- |
| VAE | `expresult/M1.2/run_20261127_continue_beta01/checkpoints/V2_best.pt` | `11e7ec231ea69436` |
| Mapper | `expresult/M1.3/run_20261127_vit_mapper_cached/checkpoints/mapper_best.pt` | `7531f6f734146433` |
| ViT-L/14 | `expresult/M1.3/pretrained/ViT-L-14.pt` | `b8cca3fd41ae0c99` |
| 扩散 20261129 | `expresult/M1.4/run_20261129_three_seeds/checkpoints/diffusion_seed20261129_best.pt` | `01c120ad0f54e49c` |
| 扩散 20261130 | `expresult/M1.4/run_20261129_three_seeds/checkpoints/diffusion_seed20261130_best.pt` | `2c432e1853322902` |
| 扩散 20261201 | `expresult/M1.4/run_20261129_three_seeds/checkpoints/diffusion_seed20261201_best.pt` | `1f6da81ba6981b05` |

三个官方测试运行及汇总的 `run_info.json` 都记录 Git HEAD `12e139fe9f89a03800249ced45728ed23002f30b`。**该提交不包含当时尚未跟踪的 M1 源文件**，因此它是运行时记录的基础提交，不是可单独检出并重现 M1.5/M1.6 的完整代码快照。核验时 M1 源文件的 SHA256 已另存于本地核验记录；不能把这项证据说成“精确 M1 Git commit 已确定”。

## 已核验的成绩口径

报告对应 `expresult/M1.6/run_20261129_official_test_80_aggregate_complete/`：sub-08，官方测试 200 张图像，每图 80 次真实 EEG，与三组独立训练的扩散模型各生成 80 次。以下为三个模型种子的均值：

| 视图 | MSE ↓ | Pearson ↑ | Cosine ↑ | 本地直接 SL ↑ |
| --- | ---: | ---: | ---: | ---: |
| 首次生成 | 0.707293 | 0.131776 | 0.128594 | 0.109026 |
| 80 次生成均值 | 0.045449 | 0.509559 | 0.491276 | 0.147551 |

四项均与原始 `summary.json` 精确比对。SL 是仓库的稀疏本地实现，仅固定 20 张图像计算，与 Xu 的口径未对齐，不能直接排名。**M1 代码及上述冻结权重确定为 DPEEG V4.0 论文模型。**论文当前比较图像条件模型、确定性映射和适用的生成基线；Train-mean 是刺激无关的训练 EEG 总体均值，保留在历史报告中供统计诊断，暂不作为论文主对比基线。历史数值不删除，也不据此改写模型成绩。

官方测试集此前已查看，上游 MVNN 白化发生在 E04 划分前，因此现有成绩属于探索性复验；正确/错配图像的扩散条件收益也不稳定。这些限制约束性能主张和独立验证状态，不改变本次论文模型的选型。独立评价及分布真实性仍需另行验证。

## 主入口复现

在仓库根目录的 `ubp` 环境：

```bash
python scripts/m1_verify_candidate.py
python main.py --m1-mode generate --candidate --model-seed 20261129 \
  --image train_images/00001_aardvark/aardvark_05s.jpg \
  --image-root /home/henrry/UBP/data/things-eeg/Image_set_Resize \
  --output expresult/M1_candidate/new_image_80.npz
python main.py --m1-mode evaluate \
  --prediction expresult/M1_candidate/new_image_80.npz \
  --output expresult/M1_candidate/new_image_eval
python main.py --m1-mode visualize \
  --prediction expresult/M1_candidate/new_image_80.npz --split Val \
  --output expresult/M1_candidate/new_image_63ch.png
```

`--candidate` 自动注入清单中的四类 checkpoint、20 步、80 次及历史噪声种子；可用 `--model-seed` 选择三份扩散权重。它在启动前校验权重 SHA256。生成程序不读取目标 EEG，评价和可视化才读取 Val 真值。实际以 M1.5 同一 Val aardvark 图像重新运行 80 次，首样本和 80 次均值与 `expresult/M1.5/run_20261129_80_val_image/sample.npz` **逐值完全相同**；评价得到 MSE **0.272523**、Pearson **0.205848**，63 通道图已生成。此为入口及冻结权重再现检查，不是新增测试集成绩。
