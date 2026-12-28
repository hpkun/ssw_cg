# ssw_cg：杀伤网构建合成实验环境

本项目为静态单周期杀伤网构建研究生成合成实例，并提供统一的方案约束检查、三目标评价和基础档案式 MOSA 小规模预实验。基础规模是 10 个侦察节点 S、4 个指控节点 D、12 个打击节点 A、20 个目标 T；允许关系由两张二值矩阵 R（S×D）和 C（D×A）表示。

## 第一次使用

1. 安装 Conda，并按 `environment.yml` 准备名为 `ssw` 的 Python 3.11 环境。已有 `ssw` 环境直接使用即可。
2. 在 Windows 双击 [开始使用.cmd](开始使用.cmd)，或在 PowerShell 中运行 `./run.ps1`。
3. 菜单按 `1` 快速生成一份实例，按 `2` 生成默认十份实例，按 `3` 复核已有实例，按 `4` 打开最近结果，按 `5` 运行程序自检，按 `6` 对指定的已保存实例运行 NSGA-II 环境诊断。

普通使用不需要填写配置或输出路径。需要调整种子、关系度数或抽样范围时，只编辑 [默认配置](configs/default.json)。程序不会在启动时安装依赖，也不会覆盖同名但内容不同的实例。

每份实例保存在 `outputs/instances/<实例ID>/`：`instance.json` 是唯一规范数据源，旁边的 CSV、中文概要、`check.json` 和 manifest 均由它派生。批次目录只保存索引和摘要，`outputs/latest.txt` 指向最近批次。输出目录不纳入 Git。`check.json` 的 L1/L2/L3 分别代表数据有效、必要条件、重核验的全局可行见证；没有 L3 证书时不会宣称已验证可行。

进一步说明见[使用指南](docs/01_使用指南.md)、[数据说明](docs/02_数据说明.md)和[验收说明](docs/03_第一阶段验收说明.md)。旧模型清理前的文件范围与备份位置记录在[盘点清单](MIGRATION_INVENTORY.md)。

## 方案评价接口

`ConstructionSolution` 按目标记录 S、D 索引和非空 A 索引集合；也可通过 `ConstructionSolution.from_certificate(check["certificate"])` 转换第一阶段证书。调用 `evaluate_solution(case, solution)` 可得到结构合法性、可行性、逐目标成功概率、原始三目标值和最小化向量 `(-f1,f2,f3)`。结构完整但违反关系、容量或门限时仍返回目标值，并标记 `feasible=False`；结构错误时不计算目标值。详见[数据与评价口径](docs/02_数据说明.md)。

## 基础 MOSA 预实验

已有已验证实例时，在 PowerShell 运行 `conda run --no-capture-output -n ssw python -m ssw_cg.preexperiment --instance outputs/instances/<实例ID> --evaluations 200 --seed 7`（将 `<实例ID>` 换成实际目录名）。仅有一份实例时可省略 `--instance`；多份实例时必须指定。结果单独写入 `outputs/preexperiments/`，包含档案过程快照、输入与源码哈希及独立复核记录。该算法是基础档案式 MOSA，不是原始 AMOSA 复现；用法和统计口径见[第三阶段说明](docs/04_第三阶段说明.md)。

## NSGA-II 环境诊断

单实例可用菜单 `6` 或运行 `conda run --no-capture-output -n ssw python -m ssw_cg.nsga2_experiment --instance outputs/instances/<实例ID> --evaluations 500 --seed 7`。十份实例批次请在 PowerShell 运行 `./run_nsga2_diagnostics.ps1`；脚本使用 `ssw` 环境并在独立目录输出结果。详见[NSGA-II 环境诊断说明](docs/05_NSGA-II环境诊断.md)。

## V2 四层任务环境

新数学模型采用四张固定任务关系矩阵、每目标多 S/D/A 节点分配和多路径概率，先以独立模块完成生成、评价与 L1/L2/L3 核验。运行 `conda run --no-capture-output -n ssw python -m ssw_cg.v2_cli quick` 可生成一份 V2 实例；将 `quick` 换为 `batch` 可生成默认十份，换为 `validate` 可复核已有 V2 实例。V2 数据保存在 `outputs/instances_v2/`，配置位于 [default_v2.json](configs/default_v2.json)。原菜单和 MOSA/NSGA-II 仍使用 V1；字段、公式和运行口径见 [V2 环境说明](docs/06_V2四层任务环境.md)。

## 前四阶段：环境冻结与中性算法基准

V2 固定环境已按预先声明的种子顺序完成盘点，现行十份实例及哈希见[环境冻结记录](docs/08_V2环境冻结记录.md)。算法实验使用独立的非作战中性资源分配基准，不调用 V2 任务评价器，也不改变 V1 算法。基准配置见 [benchmark_experiment.json](configs/benchmark_experiment.json)，运行和结果说明见[中性基准实验说明](docs/09_中性基准实验说明.md)。

PowerShell 中运行 `./run_benchmark.ps1 -Action Smoke` 可做小规模试跑；`Pilot`、`Formal`、`Analyze` 和 `Tests` 分别执行预实验、正式实验、结果分析和测试。脚本使用 `ssw` Conda 环境并把日志与结果留在 `outputs/benchmark_experiments_v2/`。本次实际正式实验的可读摘要在[正式实验报告](outputs/benchmark_experiments_v2/formal/20261228_151615_303931/formal_report.md)。

NSGA-II 标准基线核查和 9×18 至 14×28 的四档扩展对照采用独立配置，运行命令、统计口径及实际结果见[扩展规模实验说明](docs/10_NSGA-II基线核查与扩展规模实验.md)。
本轮 240 次正式运行及分规模统计、图表见[扩展实验正式报告](outputs/benchmark_experiments_v2/formal/20261228_163813_065664/formal_report.md)。
