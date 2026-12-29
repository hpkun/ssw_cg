# NSGA-II 基线核查与扩展规模对照

> 此页记录历史评价次数实验。当前脚本和分析入口已切换到[迭代实验](11_中性基准迭代实验说明.md)；下文旧命令作为实验记录保留。

本轮实验使用独立的中性资源分配基准，不改变 V2 应用环境、原有 MOSA 搜索规则或旧版 2000 FE 实验。NSGA-II 从随机个体初始化；种群大小 200，配对均匀交叉概率 0.8，每基因变异概率 0.02，触发变异时该基因必定改变。相同等级和拥挤距离的锦标赛由种子控制的随机数打破平局。最终前沿取末代种群的第一非支配层，历史档案只记录搜索轨迹。FE 包含 200 次初始化评价与 1200 代各 200 次评价，共 240200 FE。

## 扩展规模

| 规模 | 资源数 | 工作项数 | 实例种子 | 正式运行数 |
| --- | ---: | ---: | --- | ---: |
| S0 | 9 | 18 | 4001–4010 | 60 |
| S1 | 10 | 20 | 4011–4020 | 60 |
| S2 | 12 | 24 | 4021–4030 | 60 |
| S3 | 14 | 28 | 4031–4040 | 60 |

每个实例由 MOSA 和 NSGA-II 各用搜索种子 101、102、103 运行一次。预实验对每档首个实例用搜索种子 7，每算法一次，共 8 次。各算法采用相同实例、约束、目标和 FE；两算法的前沿分别重新评价。规模配置见[扩展实验配置](../configs/benchmark_experiment_scale_v2.json)。40 份实例由 `scripts/audit_benchmark_scales.py` 独立生成、复核和报告，不覆盖现有数据。

## 运行

在项目目录的 PowerShell 中运行，所有 Python 命令由 `ssw` Conda 环境执行：

```powershell
./run_benchmark.ps1 -Action Smoke -ConfigPath configs/benchmark_experiment_scale_v2.json
conda run --no-capture-output -n ssw python scripts/audit_benchmark_scales.py --config configs/benchmark_experiment_scale_v2.json
./run_benchmark.ps1 -Action Pilot -ConfigPath configs/benchmark_experiment_scale_v2.json
./run_benchmark.ps1 -Action Formal -ConfigPath configs/benchmark_experiment_scale_v2.json
./run_benchmark.ps1 -Action Tests
```

如果批次中断且配置和源码未变化，使用 `-ResumeDir 'outputs/benchmark_experiments_v2/formal/<原运行目录名>'` 恢复正式批次。`-ConfigPath` 会同时用于启动检查、前置冒烟和正式运行。脚本逐次打印进度，成功后自动分析并在终端打印 Markdown 报告路径和正文。完整日志留在 `outputs/benchmark_experiments_v2/logs/`。

每次运行的 `run_summary.csv` 记录 FE、初始和最终可行数量以及最终前沿来源。`final_fronts.jsonl` 是正式评价前沿，`progress_fronts.jsonl` 中的历史档案仅供轨迹分析。分析输出含逐运行、逐检查点、逐实例、逐规模指标 CSV，以及 `statistical_tests.csv`、`formal_report.md` 和分规模图表；逐运行等分析表带有规模、资源数和工作项数。每档的配对推断以 10 个实例为单位，先取每实例 3 个搜索种子的中位数，再做 Wilcoxon 检验；12 项检验统一做 Holm 校正。经验参考前沿不是已知最优前沿。

## 本轮实际结果

40 份实例全部通过[规模审计](../outputs/benchmark_experiments_v2/scale_audits/20261228_163324_337213/scale_audit_report.md)。8 次[预实验](../outputs/benchmark_experiments_v2/pilot/20261228_163515_996190/pilot_budget_report.md)全部达到 240200 FE 且最终前沿通过重新评价；最大档 14×28 的 NSGA-II 初始种群有 0/200 个可行个体，末代有 200/200 个可行个体。这一档的单次预实验 NSGA-II HV 为 1.20267、IGD+ 为 0.00000，MOSA HV 为 0.93163、IGD+ 为 0.18129。单实例预实验仅用于检查运行流程，正式性能结论以每档 10 个实例的配对统计为准。

正式批次[完整报告与图表](../outputs/benchmark_experiments_v2/formal/20261228_163813_065664/formal_report.md)已生成：240/240 次运行通过，每档 60 次；240 次 FE 均为 240200，最终前沿复核通过数均等于前沿规模。以下为逐运行中位数（HV 越大越好，IGD+ 与搜索时间越小越好）：

| 规模 | MOSA HV / IGD+ / 秒 | NSGA-II HV / IGD+ / 秒 |
| --- | --- | --- |
| S0 9×18 | 0.92242 / 0.17914 / 6.02 | 1.17907 / 0.00068 / 18.04 |
| S1 10×20 | 0.91641 / 0.13172 / 6.71 | 1.13940 / 0.00172 / 18.74 |
| S2 12×24 | 0.79915 / 0.26774 / 7.39 | 1.14691 / 0.00214 / 19.79 |
| S3 14×28 | 0.78766 / 0.24310 / 9.26 | 1.12395 / 0.00232 / 21.91 |

每档以 10 个实例的三次搜索中位数做配对检验：在四档中，NSGA-II 的 HV 和 IGD+ 均较优，MOSA 的搜索耗时较短；12 项检验的 Holm 校正后 p 值均为 0.02344。这里的 HV 使用各实例自己的归一化边界，不能直接用不同规模的 HV 绝对值判断规模效应。完整的均值、标准差、四分位数、置信区间、效应量与图 1—5 见正式报告。完整测试在 `ssw` 环境下为 **121 passed**。
