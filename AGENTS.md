# Python environment

Run all Python code, package installation, examples, and tests for this workspace
inside the Conda environment named `ssw`.

For PowerShell commands, use `conda run --no-capture-output -n ssw ...` so the
environment selection does not depend on shell activation persisting between calls.
Do not use the base environment or a system Python for this workspace.

# Research conventions

- This workspace contains the original static 10S/4D/12A/20T construction environment (V1) and a parallel four-relation, multi-node V2 environment. MOSA and NSGA-II still use V1; V2 currently covers instance generation, evaluation, and L1/L2/L3 validation only.
- V1 uses `SyntheticCase`, `validate_case`, and `evaluate_solution`. V2 uses separate `SyntheticCaseV2`, `validate_case_v2`, and `evaluate_solution_v2`; each model's certificate must be rechecked by its own authoritative evaluator. Never mix their instances or certificates.
- Do not reintroduce the old 32-node SDIT event reconstruction, old Pareto algorithms, or a compatibility layer. MOSA is not an AMOSA reproduction. NSGA-II is a standard baseline for environment diagnosis; formal algorithm comparisons and improvement mechanisms belong to later phases.
- Keep V1 `configs/default.json` and V2 `configs/default_v2.json` separate. V2 generated data belongs in `outputs/instances_v2` and `outputs/batches_v2`; existing different instance data must never be silently overwritten.
