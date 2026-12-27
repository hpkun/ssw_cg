# Python environment

Run all Python code, package installation, examples, and tests for this workspace
inside the Conda environment named `ssw`.

For PowerShell commands, use `conda run --no-capture-output -n ssw ...` so the
environment selection does not depend on shell activation persisting between calls.
Do not use the base environment or a system Python for this workspace.

# Research conventions

- This workspace contains the static 10S/4D/12A/20T construction study's instance generation, mathematical solution evaluation, and a basic archive-based MOSA preexperiment.
- All generated instances use the same `SyntheticCase` schema. `validate_case` handles L1/L2/L3 instance validation; `evaluate_solution` is the single source for solution constraints and objectives, including L3 certificate rechecks.
- Do not reintroduce the old 32-node SDIT event reconstruction, old Pareto algorithms, or a compatibility layer. The new MOSA is a basic archive-based baseline, not an AMOSA reproduction. Comparisons and formal optimization experiments belong to later phases.
- Keep `configs/default.json` as the single user-facing generation configuration. Generated `outputs/` are ignored by Git, and existing different instance data must never be silently overwritten.
