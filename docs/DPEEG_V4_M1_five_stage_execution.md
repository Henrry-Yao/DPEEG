# DPEEG V4.0 M1 五阶段执行记录

本记录以冻结的 sub-08 M1 论文模型为准。实验输出保存在本地 `expresult/M1_candidate/`，模型权重、EEG 数据与图像未上传仓库。

| 阶段 | 当前结果 | 证据与下一步 |
| --- | --- | --- |
| 一：恢复代码及权重 | 完成 | `main.py --m1-mode` 与六份 checkpoint 的 SHA256、绑定关系、三种子和历史运行配置通过 `scripts/m1_verify_candidate.py` 核验。 |
| 二：复现目标表格 | 完成同协议完整重跑 | 从冻结权重重新生成官方测试集全部 200 图 × 80 次 × 三种子；三份 `results.csv` 各 26 行与归档逐行完全一致。首次生成的本地 SL 重新计算，三种子汇总 `summary.json` 与归档完全相同。另对固定 Val 图像重生 80 次，首条、最终均值及八个采样次数均值与 M1.5 归档数组逐值相同。 |
| 三：固定架构与训练配置 | 完成 | `configs/eeg/dpeeg_v4_m1_candidate.json` 固定 EEG/潜变量形状、ViT、Mapper、扩散网络、三阶段训练参数、六份权重哈希和推理采样协议；核验脚本将这些字段与 checkpoint、原始训练配置逐项对照。 |
| 四：63 通道真实/生成图 | 完成 | `scripts/m1_plot_official_example.py` 从本次完整重跑保存的官方测试样例绘制真实 80 次均值、首次生成、生成 80 次均值；另用当前模型重生的 Val 样本绘图。两图均为白化后的无量纲 EEG，三列共用幅度尺度。 |
| 五：扩展受试者 | 数据预检查完成，训练未开始 | `scripts/m1_subject_preflight.py --subject sub-09` 验证 sub-09 的 Train/Val 刺激数、四次重复、63×250 形状、通道顺序和时间轴；未读取 sub-09 官方 Test。现有 Stage I–III 训练脚本写死 sub-08，且没有独立的 sub-09 从零训练 VAE 入口。下一步先提供独立受试者训练入口，再训练 sub-09 的 VAE、Mapper 与扩散权重并仅在 Train/Val 选模。 |

## 目标表格的复算结果

sub-08，官方 Test 的 200 张图像，每张 80 次真实试次；三个扩散训练种子的均值。SL 为本地固定 20 图像实现，不等同于 Xu 的 SL。该测试集此前已参与研发决策，因此这些成绩仍属探索性复验。Train-mean 只作历史统计诊断，未列为论文主对比基线。

| M1 输出 | MSE ↓ | Pearson ↑ | Cosine ↑ | 本地 SL ↑ |
| --- | ---: | ---: | ---: | ---: |
| 首次生成 | 0.707293 | 0.131776 | 0.128594 | 0.109026 |
| 80 次生成均值 | 0.045449 | 0.509559 | 0.491276 | 0.147551 |

完整重跑的三种子输出：`expresult/M1_candidate/stage2_full_test_seed{20261129,20261130,20261201}_rerun/`；重新计算首次生成 SL：`expresult/M1_candidate/stage2_full_single_draw_sl_20261201/`；最终汇总：`expresult/M1_candidate/stage2_full_aggregate_complete_20261201/`。固定 Val 图像的重生输出：`expresult/M1_candidate/stage2_val_regenerate_20261201.npz`。这项复现确认了本地模型版本与历史结果的一致性，不构成独立测试协议。

## 图像与复现命令

- 官方测试样例：`expresult/M1_candidate/stage4_full_rerun_test_seed20261129_63ch.png`，来源为本次完整重跑的 `example_first_stimulus.npz`，刺激是 aircraft carrier；其中真实均值、首次生成和 80 次生成均值与 M1.6 归档数组逐值相同。
- 当前代码重新生成的 Val 样例：`expresult/M1_candidate/stage4_val_regenerated_63ch.png`，刺激是 aardvark。生成阶段未读取真实 EEG；绘图阶段读取 Val 真实四次试次均值。

```bash
python scripts/m1_verify_candidate.py
python scripts/m1_plot_official_example.py \
  --sample expresult/M1_candidate/stage2_full_test_seed20261129_rerun/example_first_stimulus.npz \
  --output expresult/M1_candidate/example_63ch.png
python scripts/m1_subject_preflight.py --subject sub-09 \
  --output expresult/M1_candidate/sub09_preflight.json
```

M1 论文模型的选型已固定；独立性能评价仍需解决此前测试集参与研发选择及上游 MVNN 白化隔离问题。
