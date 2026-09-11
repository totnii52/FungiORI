# 运行状态

- 坐标与参考基因组审计：完成。
- 800、1600、2000、2400 bp 严格 GC 匹配数据：完成。
- 染色体独立训练、验证、测试拆分：完成。
- 107 个多研究支持、与内部窗口不重叠的外部阳性及其配对负样本：完成。
- 数据审计图：完成。
- GPU 分支训练与最终 ROC 比较：已完成。

## 最终结果

| 窗口（bp） | 染色体 3 内部 AUC | 扩展外部 AUC | 外部 AUC 95% CI | 外部 AP | 外部样本数（阳性） | token 截断比例 |
|---:|---:|---:|---:|---:|---:|---:|
| 800 | 0.633 | 0.571 | 0.495–0.645 | 0.575 | 214（107） | 0.000 |
| 1600 | 0.490 | 0.531 | 0.457–0.609 | 0.519 | 214（107） | 0.000 |
| 2000 | 0.513 | 0.544 | 0.466–0.618 | 0.539 | 214（107） | 0.000 |
| 2400 | 0.570 | 0.575 | 0.497–0.648 | 0.563 | 214（107） | 0.000 |

较长窗口没有恢复 S. pombe 的外部泛化。2400 bp 的外部 AUC 仅为 0.575，与 800 bp 的 0.571 接近，四组置信区间均覆盖 0.5。严格 GC 匹配与染色体分块后，内部测试也明显下降，说明旧随机拆分性能很可能受到组成差异和局部相似性的影响。

服务器结果位于：

```text
spombe_generalization_revision/04_branch_training_results/summary/window_comparison_metrics.csv
spombe_generalization_revision/04_branch_training_results/summary/spombe_long_window_external_roc.png
```

本机对 `GPU5` 的非交互 SSH 检查返回 `Permission denied (publickey,password)`。当前 Codex 会话不能复用 VS Code 内已有的交互式服务器认证。留存的上传包为：

```text
spombe_generalization_revision_data_archive.zip
```

需要复现时，解压到 FungiORI 项目目录后运行：

```bash
cd /path/to/FungiORI
GPU_INDEX=0 bash scripts/run_spombe_long_window_experiments.sh
```

运行前应先用 `nvidia-smi` 确认实际空闲的 GPU 编号，并据此修改 `GPU_INDEX`。
