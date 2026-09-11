# S. pombe 泛化性复核与长窗口实验

本目录保存 S. pombe 外部泛化性问题的坐标审计、严格 GC 匹配数据、染色体独立拆分、新增外部阳性候选、GPU 训练代码和绘图代码。所有文件均为新建内容，没有覆盖现有模型或既有外部验证结果。

## 已完成的数据审计

- 外部压缩包的三条染色体与内部 ASM294v2 数据一致；348/348 个内部已知序列片段只在坐标偏移 0 时完全匹配，偏移 -1 和 +1 均为 0/348。
- `chr1`、`chr2`、`chr3` 分别映射到 `NC_003424.3`、`NC_003423.3`、`NC_003421.2`。
- 压缩包的表格坐标与 BED 文件逐条一致，因此按 BED 的 0-based、左闭右开规则解释。
- 96/96 条既有 S. pombe 外部序列与参考基因组的记录坐标一致，48/48 个阳性样本的 800 bp 窗口中心正确。
- BED 轨道头中的 `db=sacCer1` 是错误元数据；实际序列为 S. pombe，不能据此选择参考基因组。

详细文件位于 `01_coordinate_audit`。

## 严格 GC 匹配和染色体拆分

`02_gc_chromosome_split` 含 800、1600、2000 和 2400 bp 四个可直接训练的数据集。800 bp 是同一数据构造下的对照组，便于判断性能变化来自窗口长度还是新的采样与拆分方法。

- 负样本与配对正样本来自同一染色体、同一个 1% GC 区间。
- 训练集仅使用染色体 1，验证集仅使用染色体 2，测试集仅使用染色体 3。
- 四个窗口的三个拆分均无完全相同序列交叉。
- 1600、2000 和 2400 bp 各含 348 个阳性和 348 个负样本。
- 800 bp 中 18 个极端低 GC 阳性找不到满足同染色体、同 GC 区间且避开起点区域的负样本，严格匹配时将其剔除，最终为 330 个阳性和 330 个负样本。剔除清单保存在对应 `dataset_summary.json`。

## 扩展外部验证集

`03_external_candidates/expanded_set` 从 OriDB 列出的四项原始 S. pombe 研究中合并 1613 条报告记录。候选位点需满足：

1. 至少两项研究共同支持；
2. 在最长 2400 bp 窗口下与所有内部阳性均不相交；
3. 与任一内部 2400 bp 阳性的最大 31-mer 包含率低于 80%。

最终保留 107 个阳性位点：染色体 1、2、3 分别为 41、45、21 个；实际最高 31-mer 包含率为 6.33%。每种窗口另配 107 个同染色体、同 1% GC 区间的负样本，因此每个扩展外部验证集共有 214 条数据。

这些位点在空间和序列层面均未进入内部阳性窗口，并由至少两项实验支持。由于上游数据库可能引用部分相同研究，论文中应保留逐项研究来源，不应把“来源研究完全独立”作为未经证明的表述。

数据来源：

- [OriDB S. pombe 下载页](https://pombe.oridb.org/download_data.php)
- [GEO GSE62108](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE62108) 提供了另一种高分辨率复制起始分析资源；本轮因本机网络证书代理未能可靠下载其数据文件，当前扩展集未混入该文件。

## GPU 训练

`scripts/train_spombe_branch_long_window.py` 只更新最终 GatedFusion 模型的 S. pombe 物种头和其物种嵌入行。编码器、局部分支、池化层、门控网络和其余四个物种头保持冻结。验证集用于早停和阈值选择；染色体 3 测试集及扩展外部集只在模型确定后评估。

服务器上一键运行：

```bash
cd /path/to/FungiORI
GPU_INDEX=0 bash scripts/run_spombe_long_window_experiments.sh
```

训练完成后的汇总表和 ROC 图已写入：

```text
spombe_generalization_revision/04_branch_training_results/summary/
```

训练脚本保存了 `tokenization_audit.json`。四个窗口的 token 截断比例均为 0。800、1600、2000 和 2400 bp 的扩展外部 AUC 分别为 0.571、0.531、0.544 和 0.575，较长窗口没有恢复外部泛化。

## 当前图表

- `05_figures/spombe_dataset_revision_audit.png`
- `05_figures/spombe_dataset_revision_audit.pdf`

图中展示四个窗口的正负 GC 分布、平均 GC 残差、染色体独立拆分样本量及新增外部阳性在三条染色体上的分布。

## 复现脚本

- `scripts/audit_spombe_external_coordinates.py`
- `scripts/build_spombe_gc_chromosome_split.py`
- `scripts/build_spombe_independent_external_set.py`
- `scripts/train_spombe_branch_long_window.py`
- `scripts/plot_spombe_long_window_results.py`
- `scripts/plot_spombe_revision_dataset_audit.py`
- `scripts/run_spombe_long_window_experiments.sh`
