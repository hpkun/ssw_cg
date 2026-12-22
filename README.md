# ssw-cg

固定 32 节点空战环境中的杀伤网全网联合重构研究程序。12 项任务均采用整数基因，在单次扰动后选择 `T→S→D→I→T` 路径或暂不配置。目标按最小化计算为 `(-加权任务收益, 重构成本, 加权平均完成时间)`；容量冲突采用约束支配。

## 模型与数据

`data/air_defense_32.json` 是唯一环境。初始活动通信关系仅从初始路径提取；事件故障标记在 `data/events/`。路径候选完整枚举，不截断。收益为 S、D、I 能力乘积；DI 与 SD 调整成本均为 1（DI 为本次明确补入的场景假设）。资源使用成本为 0。

## 算法与目录

`src/ssw_cg/` 包含环境、事件、候选、统一问题模型、标准 NSGA-II、可选容量引导变异、独立核验、实验、指标及绘图。`configs/` 保存运行参数，`tests/` 保存测试。改进算法仅改变变异抽样，使用同一问题模型和评价预算；其性能优势须通过正式实验判断。

## 运行

在 PowerShell 中使用已有 Conda 环境：

```powershell
conda run --no-capture-output -n ssw python -m pip install -e .
conda run --no-capture-output -n ssw python -m pytest tests/test_model.py -q
conda run --no-capture-output -n ssw python -m ssw_cg.cli configs/experiment.json outputs/comparison
conda run --no-capture-output -n ssw python -c "from ssw_cg.plotting import plot_results; plot_results('outputs/comparison')"
```

`max_fes` 是每次运行的严格函数评价预算；相同种子和算法的已完成运行在 `runs/` 下缓存并续用。输出包含运行摘要、压缩的 Pareto 解与收敛数据、候选数和独立核验报告。HV/IGD 使用合并最终解集形成的经验参考前沿。正式长时间实验由用户本地运行。
