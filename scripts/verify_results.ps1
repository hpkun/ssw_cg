$failed = 0
$targets = @()
foreach ($scenario in @('E0','E1','E2','E3','E4','E5','E6')) {
    $targets += "outputs/environment_revision_2/comparison/$scenario"
}
$targets += 'outputs/environment_revision_2/ablation'
foreach ($variant in @('equal','threat','link_low','link_high','activation_duration_low','activation_duration_high')) {
    $targets += "outputs/environment_revision_2/sensitivity/$variant"
}
foreach ($target in $targets) {
    if (-not (Test-Path -LiteralPath $target)) {
        Write-Output "$target missing"
        $failed++
        continue
    }
    conda run --no-capture-output -n ssw python -c "from ssw_cg.verification import verify_export; import json,sys; r=verify_export(sys.argv[1]); print(json.dumps({'target':sys.argv[1],'checked':r['checked'],'failures':len(r['errors'])})); sys.exit(0 if r['valid'] else 1)" $target
    if ($LASTEXITCODE -ne 0) { $failed++ }
}
if ($failed -gt 0) { exit 1 }
exit 0
