param(
    [ValidateSet('Smoke', 'Pilot', 'Formal', 'Analyze', 'Audit', 'Tests')]
    [string]$Action = 'Smoke',
    [string]$RunDir = '',
    [string]$ConfigPath = 'configs/benchmark_experiment_iteration_v1.json',
    [string]$ResumeDir = ''
)

$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $MyInvocation.MyCommand.Path
$oldPythonPath = $env:PYTHONPATH
$exitCode = 0
$transcriptStarted = $false
Push-Location -LiteralPath $workspace
try {
    $src = Join-Path $workspace 'src'
    $env:PYTHONPATH = if ($oldPythonPath) { "$src;$oldPythonPath" } else { $src }
    $logDir = Join-Path $workspace 'outputs\benchmark_iteration_experiments\logs'
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $log = Join-Path $logDir ("{0}_{1}.txt" -f (Get-Date -Format 'yyyyMMdd_HHmmss_fff'), $Action.ToLower())
    Start-Transcript -Path $log | Out-Null
    $transcriptStarted = $true
    Write-Host "Log: $log"

    if (-not (Get-Command conda -ErrorAction SilentlyContinue)) {
        throw 'Conda command was not found.'
    }
    & conda run --no-capture-output -n ssw python -c 'import sys,numpy,scipy,matplotlib,ssw_cg; assert sys.version_info >= (3,11); print(sys.version.split()[0],numpy.__version__,scipy.__version__,matplotlib.__version__)'
    if ($LASTEXITCODE -ne 0) { throw 'Conda ssw preflight failed.' }

    if ($Action -in @('Smoke', 'Pilot', 'Formal')) {
        $resolvedConfig = (Resolve-Path -LiteralPath $ConfigPath).Path
        & conda run --no-capture-output -n ssw python -c 'import sys; from ssw_cg.experiment_benchmark import load_experiment_config; load_experiment_config(sys.argv[1])' $resolvedConfig
        if ($LASTEXITCODE -ne 0) { throw 'Experiment configuration preflight failed.' }
    }
    if ($Action -in @('Pilot', 'Formal')) {
        & conda run --no-capture-output -n ssw python -m pytest -q tests/test_pareto_benchmark.py tests/test_algorithms_benchmark.py tests/test_analyze_benchmark.py
        if ($LASTEXITCODE -ne 0) { throw 'Benchmark preflight tests failed.' }
        & conda run --no-capture-output -n ssw python -m ssw_cg.experiment_benchmark smoke --config $resolvedConfig
        if ($LASTEXITCODE -ne 0) { throw 'Benchmark smoke run failed.' }
    }

    switch ($Action) {
        'Smoke' { & conda run --no-capture-output -n ssw python -m ssw_cg.experiment_benchmark smoke --config $resolvedConfig }
        'Pilot' {
            if ($ResumeDir) {
                & conda run --no-capture-output -n ssw python -m ssw_cg.experiment_benchmark pilot --config $resolvedConfig --resume $ResumeDir
            } else {
                & conda run --no-capture-output -n ssw python -m ssw_cg.experiment_benchmark pilot --config $resolvedConfig
            }
        }
        'Formal' {
            if ($ResumeDir) {
                & conda run --no-capture-output -n ssw python -m ssw_cg.experiment_benchmark formal --config $resolvedConfig --resume $ResumeDir
            } else {
                & conda run --no-capture-output -n ssw python -m ssw_cg.experiment_benchmark formal --config $resolvedConfig
            }
        }
        'Analyze' {
            if (-not $RunDir) { throw 'Analyze requires -RunDir pointing to a completed run.' }
            & conda run --no-capture-output -n ssw python -m ssw_cg.analyze_benchmark $RunDir
        }
        'Audit' { & conda run --no-capture-output -n ssw python scripts/audit_v2_environment.py --save-passing }
        'Tests' { & conda run --no-capture-output -n ssw python -m pytest -q }
    }
    if ($LASTEXITCODE -ne 0) { throw "$Action failed with exit code $LASTEXITCODE." }
    if ($Action -in @('Smoke', 'Pilot', 'Formal')) {
        $mode = $Action.ToLower()
        $modeDir = Join-Path $workspace "outputs\benchmark_iteration_experiments\$mode"
        $latestRun = if ($ResumeDir) { Get-Item -LiteralPath $ResumeDir } else {
            Get-ChildItem -LiteralPath $modeDir -Directory |
                Sort-Object LastWriteTime -Descending | Select-Object -First 1
        }
        if (-not $latestRun) { throw "No $mode run directory was created." }
        & conda run --no-capture-output -n ssw python -m ssw_cg.analyze_benchmark $latestRun.FullName
        if ($LASTEXITCODE -ne 0) { throw "$Action analysis failed with exit code $LASTEXITCODE." }
        Write-Host "Readable result: $($latestRun.FullName)"
        if ($Action -eq 'Pilot') {
            Get-Content -LiteralPath (Join-Path $latestRun.FullName 'pilot_iteration_report.md') -Encoding UTF8
        }
        elseif ($Action -eq 'Formal') {
            Get-Content -LiteralPath (Join-Path $latestRun.FullName 'formal_report.md') -Encoding UTF8
        }
        else {
            Import-Csv -LiteralPath (Join-Path $latestRun.FullName 'analysis\metrics_by_run.csv') |
                Select-Object algorithm,iteration,HV,GD,IGD | Format-Table -AutoSize
        }
    }
    Write-Host "$Action completed. Output remains under outputs/benchmark_iteration_experiments/."
}
catch {
    Write-Host "ERROR: $_" -ForegroundColor Red
    $exitCode = 1
}
finally {
    if ($transcriptStarted) { Stop-Transcript | Out-Null }
    $env:PYTHONPATH = $oldPythonPath
    Pop-Location
}
exit $exitCode
