# Troubleshooting

Identify which layer failed before repeating a computation. Preserve original
inputs, execution identifiers, logs and outputs. A change to chemical identity,
receptor eligibility, feature schema or evaluation membership is a scientific
decision, not a routine software repair.

## Installation and imports

Use the interpreter in which the distribution was installed. From that environment,
inspect the interpreter, package location, installed version and dependencies:

```bash
python -c 'import sys, pyedel; from importlib.metadata import version; print(sys.executable, pyedel.__file__, version("pyedel"))'
python -m pip check
```

| Symptom | Action |
| --- | --- |
| Python version rejected | Use CPython 3.14 and an isolated environment. |
| Optional chemistry import fails | Install the corresponding `cheminformatics` or `preparation` extra for the same distribution. |
| `OptionalDependencyError` when creating a boosting estimator | Install the `boosting` extra. Do not install both `xgboost` and `xgboost-cpu` in one environment. |
| Docking executable unavailable | Install the external tool separately and verify its path, version and executable identity. Installing an extra does not supply engine binaries. |

See [supported environments and external tools](environments.md) for tested
profiles and the exact installation contract. Do not bypass Python or dependency
constraints to resolve an import error.

## Experimental data and preparation

| Symptom | Action |
| --- | --- |
| `LabelCompatibilityError` | Inspect compound and target identity, assay, endpoint kind, relation, units and source-record duplication. Do not relabel IC50 as Ki or remove censoring bounds. |
| `StandardizationStatus.REVIEW_REQUIRED` | Inspect `review_reasons`, original and normalized structures, charge, fragments and stereochemistry. Retain the source identity; accept changes only under a justified chemical policy. |
| Preparation check `FAIL` | Inspect the relevant residue template, alternate-location choice, terminal atoms, atom mapping or geometry. Revalidate the corrected derivative; do not suppress a failed check. |
| `StructureLeakageError` | Inspect origin/linkage records and held-out leakage components. Exclude unsafe or unverifiable receptor derivatives; do not grant clearance just to increase coverage. |

See [data](api/data.rst), [preparation](api/prep.rst) and
[receptors](api/receptors.rst) for the corresponding contracts.

## Docking execution and recovery

Use recorded failure stage and category, rather than treating every missing
result as a failed docking. A preflight rejection means the adapter has not run.
A pending item has no matching execution outcome in the manifest.

| Symptom | Action |
| --- | --- |
| Preflight rejects input | Inspect its failure record, paths, input artifacts and provenance. Correct the invalid request before execution. |
| Engine execution error | Inspect native stdout/stderr, executable identity and parameter/input compatibility. Do not substitute another engine or invent a result. |
| Timeout or cancellation during engine execution | Use the explicit retry policy with a new execution ID and source lineage when eligible. |
| Missing, unparseable or invalid output | Retain the original evidence; inspect the engine output and parser contract. The retry policy requires an explicit context change for these categories. |
| `RunManifestFormatError` | Preserve the original file and check UTF-8, schema version and typed values. Do not silently drop malformed records. |
| Successful execution but implausible pose | Inspect coordinates, identity, localization and geometry. Execution success is not a pose-quality certificate. |

Follow [error and recovery semantics](error-recovery.md) for retry dispositions,
manifest persistence and failure history. Use `classify_study_resume_state` to
identify pending, successful and failed items before planning further execution.

## Feature assembly and modeling

| Symptom | Action |
| --- | --- |
| `FeatureProjectionError` | Check engine/scoring semantics, required score terms, pose rank and representation schema. Do not invent missing terms or a zero-valued score. |
| Incomplete structural representation | Inspect expected seeds, failed executions and missingness records. Report excluded compounds and compare on matched populations. |
| Matrix coordinate or identity mismatch | Rebuild the representation with consistent ordered feature coordinates and matching compound IDs. Do not align by array position alone. |
| Invalid grouped or nested fold assignment | Check group membership, transitive constraints, fold membership and context-specific receptor eligibility. Do not split a leakage component to fill a fold. |
| Stacking or weighting failure | Check out-of-fold coverage and candidate training identities. Fit the combiner only on training-partition predictions. |
| Non-improving structural model | Check coverage, metric direction, control quality and uncertainty. A negative scientific result is not necessarily a software defect. |

See [scientific methods](scientific-methods.md), [grouped nested selection](nested-selection.md)
and [keyed prediction tensors](prediction-tensor.md).

## Reporting a reproducible issue

Provide the installed package version, Python and dependency versions, external
engine identity if relevant, a minimal reproducer, full exception or failure
record, and the expected and observed behavior. Include seeds, schema identifiers
and file digests where relevant. Use synthetic or redistributable inputs when
possible; do not publish confidential molecules, credentials or restricted data.
Report software failures separately from scientific disagreements or limitations.
