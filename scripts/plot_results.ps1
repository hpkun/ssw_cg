$targets = @()
foreach ($scenario in @('E0','E1','E2','E3','E4','E5','E6')) {
    $targets += "outputs/environment_revision_2/comparison/$scenario"
}
$targets += 'outputs/environment_revision_2/ablation'
foreach ($variant in @('equal','threat','link_low','link_high','activation_duration_low','activation_duration_high')) {
    $targets += "outputs/environment_revision_2/sensitivity/$variant"
}
foreach ($target in $targets) {
    if (-not (Test-Path -LiteralPath $target)) { throw "Missing results: $target" }
    conda run --no-capture-output -n ssw python -c "from ssw_cg.plotting import plot_results; import sys; print(len(plot_results(sys.argv[1])))" $target
    if ($LASTEXITCODE -ne 0) { exit 1 }
}
