# 实验

运行角色有 `pilot`、`reference`、`comparison`、`ablation` 和 `sensitivity`。试跑允许用自身解集构建经验参考前沿。参考运行采用 NSGA-II 与 Proposed、独立种子 2001–2005、每次 8000 FEs，生成逐场景或逐敏感性变体的 `reference_front.csv` 与 `reference_metadata.json`。正式运行必须读取匹配的外部参考档案，种子 1001–1020、每次 4000 FEs；缺失、哈希不匹配或变体设置不匹配均报错。参考运行自身不用于证明算法优势。

顺序：运行 `run_reference.ps1` 和 `run_reference_sensitivity.ps1`，然后运行 `run_comparison.ps1`、`run_ablation.ps1`、`run_sensitivity.ps1`，最后运行 `verify_results.ps1` 与 `plot_results.ps1`。完整结果保存在 `outputs/environment_revision_2/`。长期正式实验由用户本地执行。

每次运行保存严格 FEs、CPU 与墙钟时间、初始种群重复率、最终种群可行率、首次可行和首次恢复 FEs、Pareto 解数量、HV、IGD 与 IGD+。E0 的恢复指标不适用。参考前沿、归一化上下界和 HV 参考点对同场景全部算法固定；超出 HV 参考点的方案记录数量。空近似前沿的 IGD/IGD+ 为无穷大，空参考前沿报错。

代表方案优先按加权受扰任务恢复率、成本、累计任务延时及染色体字典序选择；E0 首要比较整体完成率。代表方案只用于展示。统计以独立种子为样本，报告总数、有效数、无效种子、配对种子、Bootstrap 均值及差值区间、Wilcoxon/Friedman 检验、Holm 校正和效应量；恢复成功率使用配对二元检验。非有限指标不会静默丢弃。图表仅从已保存结果生成。

导出文件通过独立核验器重建路径、绑定、资源负载、成本、三个目标及约束违反，核查所有必要字段和环境、事件、配置、代码、参考数据哈希。旧版本与环境模型 v2 结果分目录保存。
