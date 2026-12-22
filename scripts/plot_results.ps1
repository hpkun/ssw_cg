foreach ($scenario in @('E0','E1','E2','E3','E4','E5','E6')) {
    conda run --no-capture-output -n ssw python -c "from ssw_cg.plotting import plot_results; plot_results('outputs/comparison/$scenario')"
}
