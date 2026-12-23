# 第三轮修订验证报告

本文档记录的是环境模型 v2 之前的历史验证结果，不适用于当前环境模型及其后续实验。当前模型的验证结果以最新验证报告为准。

## 修改范围

本轮在既有 32 节点、12 任务架构内完成事件后基准解码、全网候选与成本语义、共同基准个体、混合初始化、容量算子、运行统计、代表方案、独立参考档案、逐字段核验、绘图和文档修订。环境数据删除了无实际筛选作用的最低能力门槛及两个未使用的固定链路成本字段。E0 全零染色体代表原始网络，E1–E6 全零染色体保留所有健康绑定。

## 验证结果

- `conda run --no-capture-output -n ssw python -m pytest tests -q`：33 passed。
- `conda run --no-capture-output -n ssw python scripts/calibrate_deadlines.py --check --csv outputs/revision3_deadline_check.csv`：通过；现有时限与最近秩规则一致。
- [40 FEs 基础试跑](../outputs/revision3_pilot/)：E0–E6 各一个种子，40 个体；七类事件全部通过独立导出核验。
- [400 FEs 完整流程试跑](../outputs/revision3_trial400/)：3 个配对种子，40 个体，参考档案、七类事件主对比、A0–A4、六种敏感性变体均已执行。27 个目录、153 次运行，全部运行实际 FEs 为 400；独立核验检查 4838 条导出方案，全部通过。逐目录结果见 [validation_report.json](../outputs/revision3_trial400/validation_report.json)。
- 主对比、消融和敏感性共 14 组保存结果已生成 528 个 PNG/SVG 图文件；绘图过程没有运行优化器。
- `git diff --check` 通过。

## 输出目录与文件

`outputs/revision3_trial400/` 下有 `reference/E0..E6`、`comparison/E0..E6`、`ablation`、`reference_sensitivity/{equal,threat,link_low,link_high,activation_low,activation_high}` 与对应的 `sensitivity/` 目录。每个运行目录包含 `runs/`、`experiment_config.json`、`manifest.json`、`candidate_catalogue.json`、`candidate_path_stats.csv`、`run_summary.csv`、`pareto_solutions.csv.gz`、`convergence.csv.gz`、`solution_metrics.csv`、`statistics_summary.csv`、`statistical_tests.csv` 和 `verification_report.json`；参考目录另有 `reference_metadata.json`。绘图目录有 `figures/figure_manifest.json` 及 PNG/SVG 图。

## 尚未执行与模型假设

正式 4000/8000 FEs 实验未执行，试跑结果不能作为论文性能结论。正式运行需按 README 中顺序由用户本地执行，随后运行核验与绘图脚本。PowerShell 批处理脚本的等价 Python 入口已在试跑中验证，但尚未直接执行正式批处理脚本。

参考前沿是独立种子构建的经验档案，并非已知真实 Pareto 前沿。任务时限、通信距离成本和配置准备时间为固定场景假设；`configuration_addition_time_s` 不计解绑耗时，也不代表全网并行调度完成时间。上述假设保持任务书模型定义，后续研究可基于实测数据检验其外部有效性。
