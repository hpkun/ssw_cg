# Python environment

Run all Python code, package installation, examples, and tests for this workspace
inside the Conda environment named `ssw`.

For PowerShell commands, use `conda run --no-capture-output -n ssw ...` so the
environment selection does not depend on shell activation persisting between calls.
Do not use the base environment or a system Python for this workspace.

# Research conventions

- Study only full-network joint reconstruction in the fixed 32-node air-defense case.
- Preserve the stated mathematical model; all algorithms use the same `Problem`.
- Do not reintroduce CL1-CL7, local repair, or unexplained candidate truncation.
- New operators need a problem-specific reason and independent result verification.
- Keep the implementation simple; users run long experiments locally.
