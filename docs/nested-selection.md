# Grouped nested selection

Use `select_nested_outer_fold` in `pyedel.evaluation` to select one candidate
configuration per declared family within one outer training partition and refit
only the selected configurations. It supports joint early-fusion and
receptor-local fitting. It does not establish scientific efficacy.

## Inputs and leakage boundary

- Reuse the frozen `FoldPlan`, `NestedEvaluationPlan`, `FoldAssignment`, and
  `LeakageGroup` records. The assignment is verified against the plans before
  estimator creation.
- Supply exactly one `ReceptorSelectionContext` per inner fold of the requested
  outer fold and one for the outer assessment itself. Each context includes a
  `StructuralExecutionPlan` and its ordered `ReceptorView` matrices. The receptor eligibility decision field
  `held_out_components` must equal the union of the outer test components and
  the current inner validation components. The caller must supply authentic receptor eligibility
  decisions, registered receptor-state bindings and label-blind feature inputs.
  The method checks their scope and alignment; it does not recompute the
  eligibility decisions from co-crystal provenance.
- For joint early-fusion, supply `JointSelectionContext` for every context. Its training and
  held-out matrices must contain exactly the feature columns of the authorized
  local views, with the same values. Shared ligand columns must agree across
  those views. Feature order must match between training and held-out matrices.
  Use `materialize_context_matrix` or the representation builders.
- Each `SelectionCandidate` has a typed configuration identity, caller-defined
  family identity, and `RegressorFactory`. IDs are unique. Factory-created
  estimators must have independent state, including preprocessing. Reuse of a
  live estimator object within one outer selection is rejected, including a
  previously returned fitted object. The guard does not certify that an
  adapter has no hidden external state. Weak references are used when supported;
  non-weak-referenceable estimators are retained until the operation ends.
- Supply `RegressionTarget` containing exactly the outer training parents.
  Outer test labels are rejected and never passed into selection or fitting.
  The caller must keep feature selection and learned transformations fold-local.
- Supply a master seed and a fixed, label-free member reducer. The receptor-local
  path also requires a fixed receptor reducer. Reducers must be deterministic
  and group-separable, not fitted on the predictions or labels. No default
  scientific weighting or model family grid is imposed. `uniform_mean` is an
  explicit choice for both axes.

## Selection and refit

In each inner context, the receptor-local path calls `fit_predict_receptor_ensemble`
for every receptor/candidate pair and reduces receptors within that context.
The joint path uses the flat averaging API with one candidate per call,
then retains the keyed predictions of each candidate. Both paths produce
`AxisPredictions[CandidateConfigurationIdentity]`. Candidate identities remain
separate from fitted member identities. The latter are context-local slots.

For candidate `c`, with outer training set `T` and inner held-out sets `V_j`,
its selection score is

```
MAE(c) = sum_j sum_{p in V_j} |y_p - prediction_{j,p,c}| / |T|
```

Each outer training parent contributes exactly once. Inner folds can differ
in size and receptor panel. No receptor tensor is concatenated across folds.
The score is not a mean of fold-level MAEs. The best configuration in each
family minimizes pooled MAE; exact ties use lexical candidate identity. This
is a deterministic implementation rule, not a new efficacy threshold.

Seeds are derived from semantic context and candidate IDs, with receptor-state
IDs included for receptor-local fits. The flat API applies its
single-candidate seed derivation; the receipt records the seed actually passed
to the factory. Candidate and context inputs are sorted by stable identity.

After selection, refit one fresh configuration per family on all outer
training rows and predict the outer held-out rows. Apply the declared member
reducer to the context-local candidate predictions. No outer-test metric is
calculated. To evaluate all outer folds, call the operation separately for each
fold with that fold's training target and context views, then join held-out
predictions to labels by parent identity in the assessment layer.

```mermaid
flowchart TD
  A[Frozen grouped nested plan and assignment] --> V{Scope and matrix checks}
  V -->|FAIL| X[Reject without fit]
  V -->|PASS| I[Inner context fits]
  I --> J{Feature layout}
  J -->|Joint| F[Joint matrix per candidate]
  J -->|Receptor-local| R[Local receptor fits]
  R --> S[Reduce receptors within context]
  F --> O[Keyed candidate OOF predictions]
  S --> O
  O --> M[Pooled parent-level MAE]
  M --> C[Select one configuration per family]
  C --> T[Refit on full outer training membership]
  T --> P[Reduce selected members and return outer predictions]
```

The result retains the assignment fingerprint, outer membership, target
identity and unit, master seed, candidate scores and family selections, each
inner context's fit receipt and reduced candidate predictions, the outer
refit receipt, and immutable parent-keyed predictions. No estimator object is
returned. If coverage, eligibility, adapter execution, or a reducer fails, no
partial result is returned. Adaptive weighting, external validation and
other ensemble architectures are outside this operation.
