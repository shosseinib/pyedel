# PyEDEL examples

These examples demonstrate public API operations on small synthetic inputs.
They require Python 3.14 and an installed PyEDEL distribution. Neither example
runs docking, fits an estimator, or establishes a scientific performance claim.

| Example | Operation | Expected result |
| --- | --- | --- |
| `grouped_evaluation.py` | Build grouped outer and inner evaluation plans | Three outer folds, each with four training and two held-out compounds |
| `keyed_predictions.py` | Reduce a complete parent × receptor × member tensor | `CMPD_000001: 6.50` and `CMPD_000002: 5.50` |

Install a built wheel into a separate environment with the core dependencies.
Copy the example scripts into a directory outside the source checkout. Run
from that directory with the environment's Python interpreter:

```bash
python -I grouped_evaluation.py
python -I keyed_predictions.py
```

The grouped example uses supplied group identities. It does not derive
chemical similarity or validate actual assay and structure provenance. The
prediction example uses supplied predictions, not docking scores or measured
affinities. Uniform means are explicit choices, not a required scientific
architecture. See [grouped nested selection](../docs/nested-selection.md) and
[keyed prediction tensors](../docs/prediction-tensor.md) for the corresponding
contracts and their limits.

Use synthetic data, redistributable public fixtures, or explicit download
instructions for new examples. Do not commit bulk molecular datasets, licensed
tool outputs, credentials, or workstation-specific paths.
