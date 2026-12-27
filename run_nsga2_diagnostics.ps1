$ErrorActionPreference = 'Stop'
$oldPythonPath = $env:PYTHONPATH
$pushed = $false
try {
    Push-Location -LiteralPath $PSScriptRoot
    $pushed = $true
    $sourcePath = Join-Path $PSScriptRoot 'src'
    $env:PYTHONPATH = if ($oldPythonPath) { "$sourcePath;$oldPythonPath" } else { $sourcePath }
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
        throw '未找到 Conda。请先安装 Conda，并按 environment.yml 创建 ssw 环境。'
    }
    & conda run --no-capture-output -n ssw python -c "import sys, tomllib, pathlib, ssw_cg, matplotlib; assert sys.version_info >= (3, 11), 'Python 版本低于 3.11'; print('Python:', sys.version.split()[0]); print('ssw_cg:', tomllib.loads(pathlib.Path('pyproject.toml').read_text(encoding='utf-8'))['project']['version'], ssw_cg.__file__); print('matplotlib:', matplotlib.__version__)"
    if ($LASTEXITCODE -ne 0) {
        throw 'NSGA-II 批次预检查失败：请确认 ssw 环境中 Python >=3.11，且可导入 ssw_cg 和 matplotlib。'
    }
    & conda run --no-capture-output -n ssw python -m ssw_cg.nsga2_batch
    if ($LASTEXITCODE -ne 0) { throw "NSGA-II 环境诊断失败，退出码 $LASTEXITCODE" }
} finally {
    $env:PYTHONPATH = $oldPythonPath
    if ($pushed) { Pop-Location }
}
