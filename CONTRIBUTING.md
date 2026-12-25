# Contributing to PyEDEL

PyEDEL is a scientific Python library for Ensemble Docking and Ensemble Learning. Contributions must preserve scientific provenance, explicit semantics, leakage resistance, reproducibility, and the separation of experimental evidence from computational predictions.

## Development setup

PyEDEL uses Python 3.14, Poetry, and a `src/` package layout:

```bash
poetry env use python3.14
poetry install
```

Discuss dependency changes or external-engine integration in the relevant issue or pull request before implementation.

## Architectural direction

Development follows **Functional Core + Imperative Shell + Strong Gradual Static Typing**.

- Prefer deterministic/pure scientific transformations where practical.
- Isolate filesystem, subprocess, network/database, external-engine, and other side effects behind explicit adapters/boundaries.
- Prefer immutable scientific/configuration value objects where useful.
- Use semantic typing to distinguish scientifically different identities and quantities when that prevents plausible mistakes.
- Treat DataFrames as representations rather than the scientific domain model.
- Prefer explicit success/failure records and typed provenance over ambiguous sentinels.
- Refactor incrementally; do not replace the codebase wholesale.

## Branches

Use a focused branch with one of these prefixes:

```text
feat/<short-name>
fix/<short-name>
refactor/<short-name>
test/<short-name>
docs/<short-name>
ci/<short-name>
chore/<short-name>
```

Direct pushes to `main` are prohibited. Changes integrate through pull requests and squash merge after review and required checks pass.

For every new implementation slice, start from synchronized `main` and create the dedicated feature branch **before `git add` or commit**. Stage only files actually changed by the current slice. Push the explicit feature-branch name rather than `HEAD`. After squash merge, synchronize `main`, confirm `main...origin/main` is `0 0`, and delete the local feature branch.

### Pull-request boundary

Work iteratively on the slice branch. Iterative development, debugging, experiments, focused tests and local work-in-progress commits do not each require a pull request. Create **one pull request per coherent, validated implementation slice**, after that slice's specified scientific and technical acceptance gates pass.

If a slice fails its acceptance gate, keep the unmerged branch, report the blocker and stop. Do not open a completion pull request and do not merge incomplete work. A scientifically negative but valid result is not automatically a failed implementation: the software gate and the scientific direction are judged separately.

Before opening the pull request, inspect the complete diff, stage only the intended files, run the focused and applicable broader checks, and keep implementation and tests in one reviewable unit. Report the state of a slice as exactly one of `VALIDATION_PASS`, `GATE_PASS`, `PR_OPEN`, or `MERGE_CLOSED`. An owner may authorize a different pull-request boundary for a specific task; record that exception rather than treating it as the default.

## Commit messages

Use Conventional Commits, preferably with a meaningful scope when useful:

```text
feat(domain): add target identity contract
test(domain): validate target identity invariants
refactor(data): separate experimental endpoints
ci: add Python test matrix
```

## Local quality checks

Run the checks relevant to the files changed. For current package changes, the baseline local verification is:

```bash
poetry run pytest tests/unit -q
poetry check
poetry build
git diff --check
```

Run applicable lint, direct strict Pyright, coverage, installation and platform checks as specified in [CI documentation](docs/ci.md).

## Change principles

- Keep experimental measurements, docking scores, calculated free energies, and learned predictions in distinct provenance-bearing fields.
- Keep target, construct, compound, assay, endpoint, receptor state, pose, split, and run identities explicit.
- Keep large datasets, molecular-coordinate collections, docking outputs, credentials, caches, machine-local files, and temporary outputs outside Git.
- Make engine, force-field, preparation, endpoint, and split policies explicit.
- Use small deterministic fixtures for engineered tests.
- When a fixture encodes an external scientific/file format or engine output, verify the fixture against authoritative documentation, matching upstream source, or another primary source before treating it as expected behavior; synthetic fixtures are test data, not specifications.
- Do not claim scientific reproduction or validation without inspectable evidence and predefined acceptance criteria.
- Dataset and benchmark choices must be justified for PyEDEL rather than adopted automatically from another project.

## Pull requests

A pull request should state:

1. the scientific or engineering motivation;
2. the files and behavior changed;
3. the checks performed;
4. assumptions and limitations;
5. external-tool or dataset requirements, if any.

Do not commit generated bulk outputs, research datasets, secrets, or workstation-specific paths/configuration.

## Release policy

Release automation and publication policy will be documented in the repository when they are implemented.

## Continuous integration

GitHub Actions runs on PRs targeting main and pushes to main. CI quality scope
is all tracked Python under src, tests and tools. Fresh environments use the
committed Poetry lock and all extras. Python 3.14 runs the canonical unit suite.
Ruff, packaging, a clean wheel smoke check and direct Strict Pyright with zero
diagnostics are required. See [CI documentation](docs/ci.md) for reproducible
commands.

Preserve the baseline ledger and regression evidence. Routine CI cannot
regenerate the ledger or use incremental acceptance. Changes to the ledger,
checker, scope or dependency context require explicit reassessment and a
separate reviewed change with owner authorization. These checks do not authorize
changes to scientific contracts.
