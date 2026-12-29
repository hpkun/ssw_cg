# ssw_cg：V2 杀伤网构建环境

本仓库保留静态 10S/4D/12A/20T 四层任务环境。四张二值关系矩阵、三类节点能力系数、目标价值与门限、节点容量与调用成本用于生成合成实例并评价构建方案。当前提供实例生成、三目标评价和 L1/L2/L3 分层核验；尚无 V2 优化算法入口。

## 使用

按 [environment.yml](environment.yml) 准备 `ssw` Conda 环境。在 Windows 双击 [开始使用.cmd](开始使用.cmd)，或在 PowerShell 运行 `./run.ps1`。菜单可快速生成一份 V2 实例、生成默认十份、复核现有实例或打开最近 V2 批次。也可直接运行：

```powershell
conda run --no-capture-output -n ssw python -m ssw_cg.v2_cli quick
conda run --no-capture-output -n ssw python -m ssw_cg.v2_cli batch
conda run --no-capture-output -n ssw python -m ssw_cg.v2_cli validate
./run_environment_audit.ps1
```

唯一用户配置为 [default_v2.json](configs/default_v2.json)。规范实例保存在 `outputs/instances_v2/`，批次索引在 `outputs/batches_v2/`，最近批次指针为 `outputs/latest_v2.txt`。环境审计资料位于 `outputs/environment_audits_v2/`。同名但内容不同的实例不会被覆盖；现有冻结十份实例及其证书保持原样。

模型、评价与证书口径见 [V2 环境说明](docs/06_V2四层任务环境.md)，冻结实例哈希见 [环境冻结记录](docs/08_V2环境冻结记录.md)。
