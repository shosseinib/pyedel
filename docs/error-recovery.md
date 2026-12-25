# Error and recovery semantics

Use this page to distinguish pending work, preflight rejection, execution failure, and explicit retry state.

These rules describe current PyEDEL runtime contracts. They do not define external engine behavior or scientific validity.

## Study item states

A planned study item can be pending, succeeded, or failed.

| State | Runtime evidence | Manifest state | Meaning |
| --- | --- | --- | --- |
| Pending | The plan contains the item, but the manifest has no matching execution outcome. | No matching execution entry exists. | PyEDEL has no recorded execution outcome for this item. |
| Succeeded | The manifest contains `DockingExecutionSuccess`. | The success remains in the manifest. | The adapter returned a valid PyEDEL result contract. |
| Failed | The manifest contains `DockingExecutionFailure`. | The failure remains in the manifest. | The adapter recorded an execution failure with explicit provenance. |

`classify_study_resume_state()` derives these states from a study plan and a `RunManifest`.

A pending item is not a failure. PyEDEL does not invent a failure when an execution outcome is absent.

## Preflight rejection

Preflight validation runs before the adapter executes.

If preflight rejects a request, `execute_with_preflight()` returns `execution=None`.
The adapter does not run. `accumulate_study_manifest()` does not append a fabricated execution outcome.

A preflight rejection is distinct from `DockingExecutionFailure`.

## Execution failures

`DockingExecutionFailure` records an execution identifier, scientific identity, provenance, and one `DockingFailure`.

`DockingFailure` separates the workflow stage from the failure category.

### Failure stages

- `input_validation` identifies a failure before engine execution can proceed with valid execution inputs.
- `engine_execution` identifies a failure while the external engine process runs.
- `output_parsing` identifies a failure while PyEDEL reads or parses produced output.
- `output_validation` identifies output that violates a PyEDEL result or context contract.
- `unknown` preserves an unclassified stage without inventing a more specific cause.

### Failure categories

The current categories are `invalid_input`, `engine_error`, `timeout`, `resource_exhausted`, `missing_output`, `parsing_error`, `invalid_output`, `cancelled`, and `unknown`.

Stage and category answer different questions. Do not infer one from the other unless the adapter records that combination.

## Missing execution and missing output

A missing execution outcome means the study item is pending.

`missing_output` has a different meaning. It is a recorded `DockingExecutionFailure` category for an execution that did not produce a required output artifact.

Do not convert a pending item into `missing_output`.

## Retry policy

PyEDEL classifies an observed execution failure before it creates a retry item.

| Disposition | Current policy |
| --- | --- |
| `retry_eligible` | `timeout` or `cancelled` at the `engine_execution` stage. |
| `context_change_required` | `invalid_input`, `resource_exhausted`, `missing_output`, `parsing_error`, or `invalid_output`. |
| `retry_blocked` | Any failure that does not match the two policies above. |

`create_retry_study_item()` preserves the failed compound and receptor-state identities.
A retry item must use a different execution identifier from its source.
The retry stores the source identifier in `retry_of_execution_id`.

A failure with `context_change_required` also requires `retry_context_changed=True`.
This flag records an explicit recovery decision. It does not prove that the changed context is scientifically valid.

## Retry lineage and history

A retry does not replace its source failure.

`validate_study_retry_requests()` requires the source item to exist in the same study plan.
The source item must precede the retry item. The manifest must contain the source as a failed execution.

`accumulate_study_manifest()` appends new execution outcomes to a new immutable manifest.
A later success does not erase an earlier failure.

## Manifest persistence

`render_run_manifest()` writes success and failure outcomes with distinct `kind` values.
It also preserves `retry_of_execution_id` inside execution provenance.

`parse_run_manifest()` validates the versioned JSON schema and reconstructs typed domain objects.
Invalid JSON, invalid schema, or invalid typed values raise `RunManifestFormatError`.

`write_run_manifest()` writes through a temporary file and replaces the destination after the write succeeds.
`load_run_manifest()` does not mask filesystem failures. It converts invalid UTF-8 manifest text to `RunManifestFormatError`.

## Scientific boundary

Execution success means that the software execution contract succeeded.
It does not mean that a docking pose is physically valid or that a score matches experimental affinity.

A retry decision is a software recovery decision. It does not validate a changed docking context or scientific interpretation.

## Source of truth

The runtime contracts live in these modules:

- `src/pyedel/docking/executions.py` defines execution outcomes, failure stages, and failure categories.
- `src/pyedel/docking/preflight.py` defines preflight gating and rejected-request behavior.
- `src/pyedel/docking/orchestration.py` defines pending, succeeded, and failed resume states.
- `src/pyedel/docking/recovery.py` defines retry dispositions and retry validation.
- `src/pyedel/docking/study_execution.py` executes studies and accumulates immutable manifest history.
- `src/pyedel/runs.py` defines `RunManifest`.
- `src/pyedel/run_manifest_codec.py` defines strict versioned serialization.
- `src/pyedel/run_manifest_io.py` defines filesystem persistence and reload behavior.
