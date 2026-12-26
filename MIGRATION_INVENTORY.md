# 第一阶段重构前盘点

- 本地仓库：`C:\Users\HPK\Desktop\ssw_cg`；远端 `hpkun/ssw_cg` 的 main 与本地 HEAD 均为 `1029b14693b5c4c315095129bf0a010cb571b6d0`。盘点时工作树无用户未提交改动。
- 旧受跟踪内容：`src/` 15 个、`tests/` 9 个、`scripts/` 11 个、`configs/` 9 个、`data/` 11 个、`docs/` 7 个，另有 `outputs/` 下 1831 个旧实验文件。
- 清理前已将 HEAD 中旧 `outputs/` 归档到 `C:\Users\HPK\Desktop\ssw_cg_old_outputs_1029b14.zip`；SHA-256 为 `4B976727FA4E43293DC5A96395B76642F2681107097851C2CFDF56E59AE98F29`。旧源码、数据和文档也可由 Git 提交 `1029b14` 恢复。
- 另有 300 个原本被 Git 忽略的旧 `outputs/environment_revision_2/` 文件，已整体移至 `C:\Users\HPK\Desktop\ssw_cg_old_ignored_outputs_1029b14\` 保存，未与新实例混放。
- 本轮将替换旧业务代码、事件、算法、配置、测试和文档。`outputs/` 转为纯生成目录并被 Git 忽略；不会把旧输出复制进新实例。
- 独立的《杀伤网构建优化数学模型设计方案》未随本次请求附上；实现仅采用所附第一阶段方案明确写出的规模、参数、关系和分层核验要求。
