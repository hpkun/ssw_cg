# ssw-cg

固定 32 节点空战环境中的杀伤网全网联合重构研究程序。12 项任务均采用整数基因：0 表示保留事件后健康配置，正值表示用候选路径替换原配置。全部任务均可重新配置。目标按最小化计算为 `(-加权任务收益, 重构成本, 加权平均响应时间)`；容量冲突采用约束支配。

## 模型与数据

`data/air_defense_32.json` 是唯一环境。初始活动通信关系仅从初始路径提取；事件故障标记在 `data/events/`。故障链路可恢复或阻断，健康的任务绑定在原路径中断后仍保留。路径候选完整枚举，不截断。收益为 S、D、I 能力乘积；通信调整成本随距离变化。资源使用成本为 0。任务时限已按候选时间分布重新标定。

## 算法与目录

`src/ssw_cg/` 包含环境、事件、候选、统一问题模型、标准 NSGA-II、混合初始化与容量引导变异、独立核验、实验、指标及绘图。`configs/` 保存运行参数，`tests/` 保存测试。两种算法共用模型和评价预算；改进机制的性能优势须通过正式实验判断。

## 运行

在 PowerShell 中使用已有 Conda 环境：

```powershell
conda run --no-capture-output -n ssw python -m pip install -e .
conda run --no-capture-output -n ssw python -m pytest -q
conda run --no-capture-output -n ssw python -m ssw_cg.cli configs/nsga2.json outputs/pilot
./scripts/run_reference.ps1
./scripts/run_reference_sensitivity.ps1
./scripts/run_comparison.ps1
./scripts/run_ablation.ps1
./scripts/run_sensitivity.ps1
./scripts/verify_results.ps1
./scripts/plot_results.ps1
```

`max_fes` 是每次运行的严格目标函数评价预算。先构建独立参考档案，再运行七类事件的正式对比、消融和敏感性实验；敏感性变体各有独立参考档案。第三轮结果放在 `outputs/revision3/`，旧结果不能混用。`runs/` 仅复用与输入、代码和预算一致的完整运行。输出包含各次运行、代表方案、成本分解、统计摘要及独立核验报告。正式长时间实验由用户本地运行；400 FEs 仅为试跑。
