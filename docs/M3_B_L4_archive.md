# M3 B-L4 锚定 Mapper：Git 存档记录

本存档将 sub-08 的方案 B-L4 固定为**论文写作研究候选**。它是确定性的图像到 EEG 条件均值分支：

\[
\mu(I)=\bar X+D\bigl(\bar z+g(I)\bigr)-D(\bar z),\qquad
g(I)=f_{\rm Mapper}(I)-\bar z.
\]

`g=0` 时逐元素严格还原由 E04 Train 计算的 `X̄`。冻结 VAE Decoder 与 ViT-L/14；Mapper 从 M1 权重出发，以潜变量 MSE、解码波形 MSE、波形 Pearson 和去 `X̄` 后的相关损失训练。完整形状、训练配置、权重哈希及路径见[机器清单](../configs/eeg/m3_b_l4_candidate.json)。

## 固定结果与适用范围

| 口径 | MSE ↓ | Pearson ↑ | Cosine ↑ | 图像特异 r ↑ |
| --- | ---: | ---: | ---: | ---: |
| E04 Val200，真实 4 试次均值 | 0.292580 | 0.271894 | 0.274055 | 0.017476 |
| 官方 Test200，真实 80 试次均值 | 0.018192 | 0.728909 | 0.729595 | 0.031277 |

Val200 仅用于报告，checkpoint 在与之不重叠的固定 Val256 上按波形 MSE 选择，第 4 epoch 最佳。sub-08 Test80 用归档入口重新计算，四舍五入前的 MSE/Pearson/Cosine 与已有 M3 报告逐值一致。完整 A/B 对照和配对区间见 [M3.2 锚点报告](M3.2_anchor_B_report.md)。

这些数字是**已被查看过的官方 Test 上的探索性复验**。M3 B-L4 的正确/错配图像优势配对区间跨零，且其 Test80 MSE 仍高于 M2 A1/B0；不能写成已证明的图像条件收益或优于现有确定性方法。历史 MVNN 白化没有严格 Train-only 隔离。

## 存档内容

Git 中显式归档 B-L4 Mapper checkpoint（约 39 MB）、Train 锚点、冻结 M1 VAE 小型权重，以及本实验训练、比较、推理与复评脚本、配置和汇总 JSON。旧 M1 初始 Mapper checkpoint 与约 933 MB 的 ViT-L/14 本地权重未包含在 Git；机器清单记录其 SHA256，**完整重训依赖本地 M1 初始 Mapper**，图像推理依赖匹配哈希的 ViT 权重。原始 THINGS-EEG2 数据、视觉 token 缓存和逐图预测数组也不包含在 Git。

归档的 `scripts/m3_b_l4_generate.py` 只用图像输出 `[N,63,250]` 确定性均值，不读取 EEG。示例：

```bash
python scripts/m3_b_l4_generate.py \
  --image train_images/00001_aardvark/aardvark_01b.jpg \
  --image-root ../data/things-eeg/Image_set_Resize \
  --output expresult/M3.2/example_b_l4.npz
```

需要现有官方测试数据时，`python scripts/m3_b_l4_test80.py --output expresult/M3.2/b_l4_test80_new.json` 会按同一 Test80 口径只读复核。训练入口为 `scripts/m3_anchor_precheck.py` 后接 `scripts/m3_train_mapper_anchored.py --mode B --loss L4`；原始运行参数已固定在机器清单和归档的 `config.json`。

此版本尚未重训与之配套的试次残差扩散，**不能声称每张图有 80 条独立 M3 生成试次**。M1 仍是仓库 `main.py --m1-mode` 的完整三阶段论文路线；若采用 B-L4 构建完整新模型，扩散残差目标需按新 Mapper 重新定义和训练。
