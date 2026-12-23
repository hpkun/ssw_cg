# 环境模型 v2 完善修订验证

本次保持固定 32 节点、12 任务、初始配置、I-T 建边规则和 B/C/T 目标不变。

## 空间覆盖诊断

运行 `conda run --no-capture-output -n ssw python scripts/analyze_it_coverage.py`，结果保存在 `outputs/environment_revision_2/it_coverage/` 的四份 CSV 中。8 个 I 节点对 12 个 T 节点共有 96 种组合，按现有作用范围可达 91 条，覆盖率 94.79%。其中 I01–I05、I07 均覆盖 12 个目标，I06 覆盖 11 个，I08 覆盖 8 个。SAM 使用 400 km、战斗机使用 300 km；数据文件将这些参数标为“李亚雄等（2026）表4”，但尚未取得论文原表进行独立核对。因此本次未改作用范围或 I-T 建边规则。

## 候选与校准

正常候选目录只过滤未受扰任务与初始路径相同的正值候选；时限校准使用未过滤的完整候选分布。E5 中 T12 的 `S01→D03→I07` 可经故障链路恢复，阻断该链路时不可选。候选统计新增 `baseline_duplicate_filtered`，每个任务的五个处理类别之和等于枚举总数，编号连续。11 秒定义为单任务路径最大配置时间裕量，计算式为 `3×2+3×1+2×1` 秒。

## 验证记录

- `conda run --no-capture-output -n ssw python -m pytest -q`：48 项通过。
- `conda run --no-capture-output -n ssw python scripts/calibrate_deadlines.py --check`：12 项时限全部与原数据一致。
- E0–E6 分别用 proposed 算法、种子 7、种群 20、40 次评估试跑：7 个导出均通过 `verify_export`。
- 独立核验测试在同步更新候选目录哈希后，仍能拒绝未受扰任务的重复基准路径。

候选目录与代码哈希已变化，旧实验清单和参考前沿不适合后续正式对比；正式实验需重新生成参考前沿。上述小预算试跑仅验证流程连通性，不构成算法效果结论。
