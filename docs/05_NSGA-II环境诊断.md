# NSGA-II 环境诊断

此基线依照 [Deb 等人的 NSGA-II 原始论文](https://dynamics.org/~altenber/UH_ICS/EC_REFS/MULTI_OBJ/DebPratapAgarwalMeyarivan.pdf) 的快速非支配排序、拥挤距离、二元锦标赛和父子代精英选择框架；[pymoo 的算法说明](https://pymoo.org/algorithms/moo/nsga2.html)也可用于核对整体流程。离散交叉以每个目标的完整 S/D/A 配置为块，变异独立抽样 S、D、A 基因。可行性与三目标始终由现有 `evaluate_solution()` 判断。

初始种群含一份已复核的 L3 证书，其余方案随机生成结构合法编码。约束支配规则为：可行优于不可行；不可行之间比较各违反条目的无量纲总量；可行之间比较 `(-f1,f2,f3)` 的 Pareto 支配。R/C 每条计 1，容量计超载量/容量，门限计概率缺口/门限。该违反程度只用于排序，不改变评价器结果。

默认诊断参数为种群 20、预算 500 FE、交叉概率 0.9、每目标每类基因的变异概率 `1/(3×目标数)`。初始种群和每个子代的评价均计入 FE；最终第一非支配层另行调用评价器复核，不计入搜索 FE。输出目录为 `outputs/nsga2_diagnostics/`，包含运行摘要、最终种群、最终可行第一层、轨迹、过程快照与复核结果；摘要还记录违反程度、资源负载、逐目标概率和目标取值范围，不写回实例目录。完整十份实例批次通过 `./run_nsga2_diagnostics.ps1` 启动，输出到 `outputs/nsga2_batches/`，并对环境 1001 额外重复一次检查确定性。

MOSA 的新增 `proposal_trace.csv`、`violation_details.csv`、`archive_rejections.csv` 分别记录操作、评价器违反详情和档案插入原因。旧的 100 FE 数据没有这些逐次记录，不能倒推。新诊断不改变邻域随机数顺序或接受准则。

这些输出用于检查当前固定合成环境和基础算法接口；单种子批次不是正式算法性能比较。
