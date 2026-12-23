# 环境模型 v2 验证记录

本轮使用 Conda `ssw` 环境。`pytest -q` 通过 37 项测试。固定环境保持 32 节点和 12 任务，生成关系数量为 TS 35、SD 21、DI 32、IT 91。无扰动全零染色体得到 B=12、C=0。时限校准脚本的 `--check` 通过。

`outputs/environment_revision_2/pilot/` 是两个算法、三个配对种子、每次 400 FEs 的程序试跑。`outputs/environment_revision_2/scenario_smoke/` 对 E0—E6 做了每组 40 FEs 的入口检查，并逐场景运行导出核验。这些结果不属于正式论文比较。正式参考档案与 20 次重复实验由用户按 README 的脚本在本地运行。

旧版结果保留在原来的输出目录；它们与 v2 的候选集、B/C/T 定义不同，不得混合统计。
