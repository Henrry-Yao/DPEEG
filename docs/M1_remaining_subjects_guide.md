# M1 其余受试者逐人运行指南

已完成 sub-08、sub-09。剩余顺序建议为 `sub-01`、`sub-02`、`sub-03`、`sub-04`、`sub-05`、`sub-06`、`sub-07`、`sub-10`。每次只运行一人；每人独立训练 VAE、Mapper、三颗扩散种子，不混合受试者 EEG。冻结的 ViT-L/14 视觉特征缓存可共用。

在 WSL 的项目目录、`ubp` Python 环境中，对每位受试者依次运行：

```bash
python scripts/m1_run_one_subject.py --subject sub-01 --phase preflight
python scripts/m1_run_one_subject.py --subject sub-01 --phase train
python scripts/m1_run_one_subject.py --subject sub-01 --phase freeze
python scripts/m1_run_one_subject.py --subject sub-01 --phase test
python scripts/m1_subject_progress.py
```

之后把 `sub-01` 改为下一位。`train` 顺序执行 Train/Val 预检查、100 轮上限的 VAE、Val 选模的 Mapper、Mapper 正确/错配诊断及三种子残差扩散训练；默认复用 `expresult/M1.7/sub-09/vit_cache/` 的图像 tokens。如果该缓存不存在，会在 `expresult/M1_subjects/shared_vit_cache/` 建立一份。训练过程不打开官方 Test。

`freeze` 在训练完成后写入 `expresult/M1_subjects/<subject>/test_protocol.json`，记录模型与 `test.pt` 哈希、采样参数和指标口径；它只校验测试文件身份，不计算测试成绩。请先查看该文件，再执行独立的 `test` 命令。`test` 在 200 张官方测试图像上每图生成 80 条 EEG，分别运行三颗预定训练种子，汇总 MSE、Pearson、Cosine 和本地 SL，并为每颗种子保存一张 63 通道真实/生成对照图。不会根据 Test 重新选权重。

每人的输出在 `expresult/M1_subjects/<subject>/`：

| 路径 | 内容 |
| --- | --- |
| `vae/`、`mapper/`、`diffusion/` | 独立权重、配置和训练日志 |
| `mapper_eval/` | Val 正确与错配图像诊断 |
| `test_protocol.json` | Test 前冻结的权重和评价协议 |
| `test80_seed<seed>/` | 逐种子指标、样例数组和 63 通道图 |
| `test80_aggregate/` | 三种子均值±标准差及逐种子 CSV |

每步遇到已完成目录会跳过；遇到未完成目录会停止并保留现场，不会自动覆盖。若训练中断，应先查看该阶段日志和 checkpoint，再决定如何继续。`python scripts/m1_subject_progress.py` 只读取各人完成的汇总 JSON，不加载 EEG；显示已完成/待完成受试者及当前描述性总体均值。十人全部完成之前，当前总体数值只代表已完成者。

本流程沿用历史预白化 THINGS-EEG2 数据。官方 Test 在此前项目分析中已被查看，结果仍属探索性；本地 SL 与 Xu 的实现并不完全一致。Train-mean、Ridge 和高斯残差保留为诊断，不列入论文主对比方法。
