$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
& conda run --no-capture-output -n ssw python -m ssw_cg.nsga2_batch
if ($LASTEXITCODE -ne 0) { throw "NSGA-II 环境诊断失败，退出码 $LASTEXITCODE" }
