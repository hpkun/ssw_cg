$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
Push-Location $root
$oldPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = if ($oldPythonPath) { "$(Join-Path $root 'src');$oldPythonPath" } else { Join-Path $root 'src' }
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
        throw '未找到 Conda。请先安装 Conda，并按 environment.yml 创建 ssw 环境。'
    }
    & conda run --no-capture-output -n ssw python -c "import sys; assert sys.version_info >= (3, 11)"
    if ($LASTEXITCODE -ne 0) {
        throw 'ssw 环境不可用或 Python 版本低于 3.11。请检查 environment.yml。'
    }
    & conda run --no-capture-output -n ssw python -m ssw_cg
    if ($LASTEXITCODE -ne 0) { throw "程序退出码：$LASTEXITCODE" }
} finally {
    $env:PYTHONPATH = $oldPythonPath
    Pop-Location
}
