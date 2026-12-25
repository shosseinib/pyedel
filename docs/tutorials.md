# Tutorials

These two deterministic tutorials exercise installed PyEDEL using synthetic
inputs. They do not execute docking, fit estimators, or establish any
scientific performance claim. See [supported environments](environments.md)
for the installation contract and optional capabilities.

## Prepare a tutorial environment

Use CPython 3.14. Obtain a built wheel from the matching repository revision.
For a source checkout, `poetry build` produces the development distribution.
Install the wheel in a separate environment, replacing the placeholder with
its actual filesystem path:

```bash
python3.14 -m venv pyedel-tutorial-env
pyedel-tutorial-env/bin/python -m pip install /path/to/pyedel-0.3.0-py3-none-any.whl
```

The commands below assume the environment is activated and the example scripts
from that same revision have been copied to a working directory outside the
checkout. The examples require only core dependencies. The source is included
from the executable files, so the tutorial and its validation share one source.

## 1. Construct grouped nested evaluation plans

Goal: keep linked compounds in the same partition and construct the inner
selection folds using only outer training compounds.

1. Construct six curated identities and three supplied parent groups.
2. Call `build_grouped_fold_plan` for three outer folds, then build two inner
   folds separately from each outer training set.
3. Pair plans using `build_nested_evaluation_plan` and verify disjoint
   compound and group membership at both levels.

```{literalinclude} ../examples/grouped_evaluation.py
:language: python
```

Run `python -I grouped_evaluation.py`. Expected output:

```text
Outer fold 1: 4 training, 2 held out
Outer fold 2: 4 training, 2 held out
Outer fold 3: 4 training, 2 held out
```

The grouping IDs are fixtures, not a chemical similarity calculation. The
example does not establish real assay, ligand, or structure provenance. A
scientific evaluation also needs receptor eligibility, fold-local learned
transformations, and independent held-out assessment. See
[grouped nested selection](nested-selection.md).

## 2. Reduce receptor and learner predictions

Goal: retain the identity of every parent, receptor state, and fitted member
while aggregating an already computed prediction tensor.

1. Declare two synthetic parents, two receptor states, and two member slots.
2. Supply all eight keyed predictions, deliberately reversing the cell order.
3. Reduce each axis with `uniform_mean`; compare both reduction orders and
   verify parent-keyed values.

```{literalinclude} ../examples/keyed_predictions.py
:language: python
```

Run `python -I keyed_predictions.py`. Expected output:

```text
CMPD_000001: 6.50
CMPD_000002: 5.50
```

These values are supplied predictions rather than docking scores, pose
metrics, or measured binding affinities. Uniform means are explicit choices,
not required or optimal scientific weights. Other reductions can depend on
order. See [keyed prediction tensors](prediction-tensor.md) and
[context-bound receptor-local regression](receptor-ensemble.md).
