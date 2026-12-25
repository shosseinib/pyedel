# Continuous integration

The GitHub workflow runs for pull requests targeting main and pushes to main.
Actions are pinned to reviewed commit SHAs, the token has
read-only contents permission, and checkout credentials are not persisted.

Poetry 2.5.1 creates a fresh environment using the explicit interpreter selected
by setup-python. Installation uses all extras from the committed Poetry lock.
CI does not reuse a developer's environment. The lock pins Ruff, Pyright and
coverage as development tools; runtime requirements remain unchanged.

The unit job uses Python 3.14. It runs tests/unit with pytest and
reports coverage without a hard percentage threshold. Existing optional or
external-evidence tests may skip when their prerequisites are unavailable.
The quality job runs Ruff lint and format checks over src, tests and tools,
validates project metadata with `poetry check`, builds wheel/sdist
artifacts, compares every packaged Python module with source, and installs the
wheel without dependencies in a clean Poetry environment. Core imports verify
that optional preparation dependencies are not required by the base package.

Two exact-file Ruff E402 exceptions preserve existing RDKit importorskip
guards. All other default lint rules and formatting checks apply to the full
configured scope. The strict job runs direct static analysis.

## Active strict typing policy

CI runs the `Strict Pyright` job directly:

```bash
poetry run python -m pyright --project pyrightconfig.json \
  --pythonpath "$(poetry env info --executable)" --warnings
```

The configuration remains strict, targets Python 3.14 and includes `src`,
`tests` and `tools`. The pinned checker is Pyright 1.1.412. The acceptance
target is zero errors, warnings and informational diagnostics. The
`--warnings` flag makes warnings fail the process but does not independently
make informational diagnostics fatal. Review the reported counts.
No global diagnostic suppression is authorized.

CI requires direct strict checking. The historical baseline ledger, replay tool and associated regression
records remain in the private development history.

## Merge validation

Verify successful CI, canonical local validation evidence and review for the
revision proposed for merge. When hosted branch protection is unavailable,
these project gates remain mandatory and must be checked explicitly.
Merge requires separate owner authorization.

## Private regression fixtures and public distributions

The public source tree contains the standalone unit suite and its inline
synthetic inputs. Run it from the source export with the pinned Poetry
environment. The private development suite also uses separate regression
fixtures and evidence-dependent tests, which are outside the public tree.

Public validation covers this suite, strict typing, package contents, clean
installation, the documented examples, and the documentation build. The
private full-suite report records the broader regression coverage.
