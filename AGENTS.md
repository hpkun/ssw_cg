# Python environment

Run all Python code, package installation, examples, and tests in Conda environment `ssw`.
For PowerShell commands use `conda run --no-capture-output -n ssw ...`.

# Research conventions

- This workspace contains only the V2 static 10S/4D/12A/20T four-relation environment: instance generation, evaluation, export, and L1/L2/L3 validation.
- `SyntheticCaseV2`, `validate_case_v2`, and `evaluate_solution_v2` are the authoritative V2 types and checks. A locally feasible task is not proof of global feasibility; recheck the full certificate.
- Do not restore retired V1 or neutral benchmark models, algorithms, data, scripts, or compatibility wrappers. V2 optimization algorithms are a later phase.
- Keep `configs/default_v2.json` as the single user-facing configuration. Preserve frozen instances and certificates under `outputs/instances_v2/`; never silently overwrite different data with the same instance ID.
