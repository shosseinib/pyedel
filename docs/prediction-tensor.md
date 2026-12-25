# Keyed prediction tensors

Use pyedel.modeling.PredictionTensor to reduce already computed predictions in one evaluation context. Supply the intended ordered parent, receptor-state and member axes, then supply one PredictionCell per combination. The order of incoming cells is immaterial. Parent and receptor identities use CompoundIdentity and ReceptorStateIdentity. Use FittedLearnerIdentity for predictions from fitted members or CandidateConfigurationIdentity for a candidate-evaluation tensor. One tensor uses one kind of member identity.

A fixed reducer takes a read-only mapping from each surviving key to a read-only mapping of the identities on the axis being reduced and their scalar predictions. It returns one finite scalar for each surviving key. PyEDEL rejects missing or unexpected output keys and orders the result by the declared axes. A reducer that assigns a numerical value to the wrong key violates the reducer contract. PyEDEL can verify the returned keys and values but cannot infer the reducer's intent.

```python
from pyedel.modeling import uniform_mean

# tensor is a validated PredictionTensor assembled from keyed cells.
per_receptor = tensor.reduce_learners(uniform_mean)
per_parent = per_receptor.reduce(uniform_mean)
```

Call reduce_receptors first to select the reverse order. The intermediate records the context, parents and remaining axis. The final result is a read-only mapping keyed by parent. Mixed reductions, such as a mean and median, can give different results when reversed. Uniform mean is supplied as an explicit operator. Caller-provided operators can inspect the keyed axis and implement other fixed summaries.

```mermaid
flowchart LR
    C["Keyed cells in one context"] --> T["Validated parent × receptor × member tensor"]
    T -->|Reduce members| R["Parent × receptor"]
    T -->|Reduce receptors| L["Parent × member"]
    R -->|Reduce receptors| P["Parent-keyed predictions"]
    L -->|Reduce members| P
```

The tensor validates keyed assembly and applies fixed reductions. The caller declares the evaluation context and axis membership. Receptor eligibility, fit lineage, fold-local selection, adaptive weighting and scientific performance require separate validation.

## Methodological context

Mohammadi et al. motivates preserving receptor multiplicity when combining ensemble-docking evidence with learned predictors. The tensor keeps that dimension separately addressable during reduction. [Ensemble learning from ensemble docking: revisiting the optimum ensemble size problem](https://doi.org/10.1038/s41598-021-04448-5)

Harris et al. explains array programming and reduction along explicit dimensions. The package uses keyed identities to guard those dimensions, and tests compare its reductions with independently calculated NumPy references. [Array programming with NumPy](https://doi.org/10.1038/s41586-020-2649-2)

The published work motivates the design. The keyed assembly and reducer interface are PyEDEL contracts.
