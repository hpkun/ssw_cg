# Python environment

Run all Python code, package installation, examples, and tests for this workspace
inside the Conda environment named `ssw`.

For PowerShell commands, use `conda run --no-capture-output -n ssw ...` so the
environment selection does not depend on shell activation persisting between calls.
Do not use the base environment or a system Python for this workspace.

# Research conventions

- This workspace now contains only the first stage of the static 10S/4D/12A/20T construction study: synthetic instance generation, export, and layered validation.
- All generated instances use the same `SyntheticCase` schema and the authoritative `validate_case` checker. A locally feasible task is not proof of global feasibility; a rechecked full certificate is required.
- Do not reintroduce the old 32-node SDIT event reconstruction, old Pareto algorithms, or a compatibility layer. MOSA, comparisons and formal optimization experiments belong to later phases.
- Keep `configs/default.json` as the single user-facing generation configuration. Generated `outputs/` are ignored by Git, and existing different instance data must never be silently overwritten.
