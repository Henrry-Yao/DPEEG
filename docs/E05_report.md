# 《E05 EEG 数据预处理隔离修复与独立复验准备报告》

**状态：部分完成；结论：需要补充。** 本轮完成本地代码、E01–E04 记录、固定划分、官方文件清单及少量视觉缓存元数据审计；未下载 EEG 波形，未拟合新 MVNN，未训练模型。定量数值见 [`results.csv`](../expresult/E05/results.csv)，机器可读结论见 [`summary.json`](../expresult/E05/summary.json)。

## 1. 数据来源与获取状态

本地 `../data/things-eeg/Preprocessed_data_250Hz_whiten/sub-08/` 有 `train.pt`（2,106,803,096 字节）与 `test.pt`（509,060,116 字节），没有找到 `Raw_data` 或明确的未白化副本。E04 已核查 `train.pt` 为 `[16540,4,63,250]`，`test.pt` 为 `[200,80,63,250]`。现有 PT 因已经白化，不能用于重新估计严格隔离的白化矩阵。

[NEMAR nm000232 v1.1.1](https://www.nemar.org/dataset/nm000232) 提供 BIDS 格式 EEG；其[官方 manifest](https://data.nemar.org/nm000232/v1.1.1/manifest.json) 中，sub-08 四个 session 的 `task-train` 共 20 个 BDF、20 个 events TSV 及 60 个 JSON/通道侧车，共 100 个条目、4,657,081,599 字节（约 4.34 GiB）；BDF 占 4,650,573,397 字节。单个 events TSV 抽样读到 `onset, sample, trial_type, tot_img_number` 等 12 列；示例 `tot_img_number=7782`。未获取任何 BDF 波形，故文件内容、单位和与本地 PT 的逐事件对应尚未核实。该 BIDS 版本也不能直接当作本地预处理脚本期望的 `Raw_data/.../raw_eeg_train.npy`；必须先核查格式转换、事件编号和版本对应。[NEMAR 数据仓库说明](https://github.com/nemarDatasets/nm000232)描述了四个 session 与训练 run 的组织方式。

[OSF 项目](https://osf.io/3jk45/) 的 API 可见 Raw EEG data 子组件，但该组件的 osfstorage 列表为空，本轮未取得可核验的原始 NPY 文件和大小清单。下载计划在 [`download_plan.csv`](../expresult/E05/download_plan.csv)。运行前检查的可用空间为 953,170,604,032 字节；空间充足不构成下载授权。数 GB 下载须另获授权，且应先确认是否能按实际需要缩小 20 个 run 的集合。

## 2. 固定划分与预处理独立性

E04 的 [`split_manifest.csv`](../expresult/E04/split_manifest.csv) SHA256 为 `0825f897f64bde8f9a06fdc559b3d2183ca3443e1dcf22cc63408e73c3b71026`，与 E04 记录一致。16,540 个刺激图像路径唯一，Train/Val/Holdout 分别为 11,578/2,481/2,481 个，每图像 4 个已选试次。四个 session 的 Train 已选试次数分别为 11,540、11,616、11,550、11,606；这只说明固定清单中有 Train 试次，不能证明原始可用试次或协方差数值稳定。E04 没有开始 Encoder/Decoder 训练或 Holdout 评价。

本地 [`process_eeg_whiten.py`](../preprocess/process_eeg_whiten.py) 的 MVNN 按 session、图像条件和 epoch 计算协方差；`sigma_part[1]` 来自原始完整训练分区，随后同一个 `sigma_inv` 应用于 train 和 test。**如果现有 PT 确由此脚本产生**，E04 后来从 train.pt 分出的 Val/Holdout EEG 已参与白化矩阵估计，因而 E04 内部 Holdout 不满足预处理隔离；test.pt 的白化矩阵则没有使用原 test 分区的协方差。脚本确实计算了 test 协方差，但选用语句是 `sigma_tot = sigma_part[1]`。PT 缺少生成命令和矩阵哈希，文件来源只能通过代码路径推断，尚不能将该推断当作文件级证明。

需要特别区分[原作者公开的预处理工具](https://github.com/gifale95/eeg_encoding/blob/main/02_eeg_preprocessing/preprocessing_utils.py)：其 `sigma_part.mean(axis=0)` 会合并 train 与 test 分区；本地脚本改为只选原 train。若 PT 来自原作者版本，test.pt 也可能含测试统计量。未锁定实际生成版本前，不能断言 test.pt 完全避免了此类泄漏。

本地脚本设 63 通道固定顺序、原始 epoch `-0.2` 至 `1.0` 秒、基线校正、降采样至 250 Hz，最后取末 250 点。实际输出时间轴对应刺激后约 `0` 至 `0.996` 秒，每点 4 ms；数据单位和 BIDS 转换后的通道/事件细节仍待真实原始波形核对。脚本还用种子 `20200220` 在每条件选训练重复试次，先保留每 session 最多 2 次，再合并为每图像 4 次；重建时必须证明选中的原始 trial 与 E04 清单的 session 和顺序一致，不能只凭形状判断。

## 3. Train-only MVNN 修复协议与实际进度

保留 E04 的原划分及哈希。取得未白化 EEG 后，先建立 `BDF event/sample/run/session → 原始 trial_id → tot_img_number → 本地图像路径/image_index → E04 split` 的核对表；特别验证重复事件、目标事件及被丢弃试次。固定滤波、通道、基线、裁剪、降采样和重复试次选择规则后，以每个 session **仅 Train** 的 epoch 估计协方差，按训练图像条件平均；记录条件数、试次数、最小特征值、条件数及必要的收缩/正则化。将同一个该 session 的 Train 矩阵应用于其 Train/Val/Holdout。任何标准化、PCA 或数据驱动的伪迹阈值也只由 Train 拟合。若某 session 的 Train 原始试次不足或映射不成立，停止该 session，不能借用 Val/Holdout。

先对少量已映射试次做端到端检查：63 个通道名称与顺序、1000→250 Hz、实际 250 点时间轴、单位、有限值比例、异常通道、刺激/试次配对和矩阵数值稳定性。随后才考虑完整重建。**本轮没有真实未白化 EEG，因此上述拟合、应用和数值验证均未执行。**

## 4. 视觉特征缓存

本地 [`base/data_eeg.py`](../base/data_eeg.py) 的生成分支使用 `open_clip.create_model_and_transforms('RN50', pretrained='openai')`、冻结参数、`eval()`、`encode_image`，并对每个特征做 L2 归一化。图像先读取 `Image_set_Resize`，经过低/中/高模糊变换、`ToTensor` 和 CLIP 均值/标准差归一化；`avg` 是三者均值。代码路径未见 EEG Adapter 参与图像缓存生成。旧缓存 311,586,572 字节；E04 验证四个 tag 各覆盖 16,540 个路径且每行 1024 维，本轮三个样本的 medium 范数约为 1，avg 与三 tag 均值最大差为 0。缓存以图像路径为键，E04 已核对覆盖固定划分。

然而现有旧缓存缺生成命令、OpenCLIP 权重哈希和预处理版本证明；当前代码还使用带配置哈希的新缓存文件名，不能反向证明旧文件由当前代码生成。故**仅有条件可复用**：在重新训练前需做少量图像的确定性特征重算与旧缓存逐键比较，确认图像、模糊参数、权重和归一化一致；不需要全量重算。缓存本身不含已观察到的 EEG 适配器，但文件级来源仍未完全确认。

## 5. 三种评价路线

| 协议 | 独立性与可用性 | 成本及局限 | 判断 |
|---|---|---|---|
| A：E04 固定 Holdout + 未白化数据重处理 | 理论上可实现 Train-only MVNN 与固定刺激隔离；NEMAR 已定位候选 BDF，但映射与文件内容待核 | 至多 4.657 GB 的当前候选文件，另需格式适配和少量计算；下载前可继续筛选 run | **首选，当前需要补充** |
| B：train.pt 内部训练/验证 + 原 test.pt 最终辅助评价 | 两组原刺激不同；若 PT 来自本地脚本，test MVNN 未用 test 统计量 | PT 来源未封存；原作者版本可能合并 test 协方差；旧 test 在历史研究中反复观察，无法作为盲化独立测试 | **仅有条件辅助，当前不能证明独立** |
| C：无法取得原始波形时 | 可保留旧 PT 做探索性分析或寻找版本明确的未白化来源 | 无法修复 E04 内部 Holdout 的既有白化；结果不能称严格隔离复验 | **暂缓严格复验** |

## 6. 里程碑结论与下一步

- **未白化 EEG**：官方 NEMAR 文件清单已定位 sub-08 候选 BDF，本地未取得；BDF 内容和与本地试次映射尚未验证。
- **Train-only MVNN**：固定划分及每 session Train 数量已核对，实际矩阵估计因无未白化波形而未执行。
- **EEG—图像—试次配对**：现有 PT 内部的图像路径、试次及 session 索引可追溯；NEMAR 原始事件到 E04 试次的跨版本配对尚未证明。
- **视觉缓存**：代码路径和抽样数值支持冻结 RN50 特征；旧文件缺完整来源信息，仅有条件复用。
- **test.pt**：最多用于有明确历史暴露和预处理来源限制的辅助评价，目前不能宣称严格独立。

最科学且成本可接受的路线是先确认 NEMAR/OSF 与本地事件编号的转换关系、缩减下载清单，再经用户授权获取必要的 sub-08 未白化 train run，按 E04 原划分重算 Train-only MVNN。完成试次映射和小批次处理检查后，才具备重新执行 E04 的条件。本轮未改动 E01–E04，未打开封存 Holdout 用于模型选择。
