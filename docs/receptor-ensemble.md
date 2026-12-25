# Context-bound receptor-local regression

Use `fit_predict_receptor_ensemble` to fit selected regression configurations
in one evaluation context and obtain a complete keyed prediction tensor.
The caller supplies the structural execution plan, ordered `Fold`, verified
origin/chain-to-state registry bindings, training and held-out matrices,
training-only regression target, selected configurations and deterministic
seed policy. No docking or model selection is performed by this operation.

Construct the `ReceptorView` matrices with `materialize_context_matrix` for
one eligible origin at a time, or select the registered receptor subspace and
use `build_receptor_expert_views` and `materialize_modeling_matrix`. In the
same fold, `build_early_fusion_view` or `materialize_context_matrix` with the
entire ordered panel provides a joint early-fusion representation. Supply that
matrix to the `LearnerCandidate` and `fit_averaging_regressor` interfaces.
The same training-only labels and held-out parent set can be used for both
architectures. The fitting operation does not choose an architecture.

Each `ReceptorView` must correspond to one registered origin/chain execution
binding in the supplied structural plan. There must be exactly one state per
binding in this interface. The plan must cover the exact held-out parent ×
origin/chain rectangle. Use the same context and the exact ordered training
and validation memberships from `Fold`. The operation validates the declared
eligible pool, clearance-decision equality, state identity, structural
reference, feature coordinates and train/held-out schemas before creating
estimators. It preserves the plan and returns the original fold, target ID and
unit, and one fit receipt per receptor/member, including the candidate ID,
algorithm-family ID, coordinate signature and seed.

```python
from pyedel.modeling import fit_predict_receptor_ensemble, uniform_mean

# Caller supplies the authorized plan and ordered receptor views, a Fold,
# selected ReceptorLearner objects, training-only RegressionTarget and a
# seed policy (context, receptor_state, member_identity) -> integer.
result = fit_predict_receptor_ensemble(
    plan=plan,
    fold=fold,
    views=views,
    learners=learners,
    training_target=training_target,
    seed_policy=seed_policy,
)

# Uniform reduction is explicit and optional.
predictions = result.tensor.reduce_receptors(uniform_mean).reduce(uniform_mean)
```

```mermaid
flowchart LR
    T["Frozen context + structural plan"] --> V["Registered receptor views"]
    F["Training-only target + selected factories"] --> M["Independent receptor × member fits"]
    V --> M
    M --> P["Held-out keyed prediction tensor"]
    P --> R["Caller-selected ordered reductions"]
    M --> L["Fit receipts"]
```

The library calls each factory separately and supplies only training rows and
training labels to `fit`. The held-out rows go to `predict` after fitting.
No held-out labels are accepted. A factory must satisfy the fresh
estimator contract, including across calls. Repeated estimator objects in a
single call are rejected. An adapter failure or invalid prediction raises
`ReceptorMemberError` with the context, receptor, member, phase and chained
cause. No incomplete tensor, missing-member fallback or implicit reduction
is returned.

The external origin/chain-to-state crosswalk and the correctness of the
supplied fold/eligibility decision are upstream evidence. This operation
checks consistency against the supplied records, not the underlying raw
structures, ligand grouping, feature-generation history or experimental
labels. It cannot certify an arbitrary adapter or recover whether a matrix
was previously transformed using held-out data. Fit-local preprocessing
belongs in each fresh estimator. Grouped nested candidate selection is a
separate operation. No new scientific efficacy claim follows from this API.

## Methodological context

- Mohammadi et al. (2022), *Ensemble learning from ensemble docking: revisiting
  the optimum ensemble size problem*. Scientific Reports.
  https://doi.org/10.1038/s41598-021-04448-5. Motivates preserving multiple
  receptor-dependent views when constructing learned predictions.
- Pedregosa et al. (2011), *Scikit-learn: Machine Learning in Python*. JMLR
  12:2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html. Motivates a
  common fit/predict interface and composable estimator abstractions.

These references motivate the design. Neither defines PyEDEL's context or
prediction identity contracts.
