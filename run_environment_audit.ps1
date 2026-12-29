$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$oldPythonPath = $env:PYTHONPATH
Push-Location -LiteralPath $root
try {
    $src = Join-Path $root 'src'
    $env:PYTHONPATH = if ($oldPythonPath) { "$src;$oldPythonPath" } else { $src }
    if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
        throw '未找到 Conda。请先按 environment.yml 创建 ssw 环境。'
    }
    & conda run --no-capture-output -n ssw python scripts/audit_v2_environment.py @args
    if ($LASTEXITCODE -ne 0) { throw "V2 环境审计退出码：$LASTEXITCODE" }
} finally {
    $env:PYTHONPATH = $oldPythonPath
    Pop-Location
}
