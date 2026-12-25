# PyEDEL

**An ensemble learning-based Python library over ensemble docking results**

PyEDEL is a target-agnostic Python package for building, evaluating, and
interpreting ensemble-learning models over receptor-ensemble docking results
with leakage-resistant validation.

## Capabilities

Version `0.3.0`. The library provides typed scientific
identities, docking adapters and execution records, feature representations,
receptor-local modeling, keyed prediction tensors, ensemble learners, and
grouped nested candidate selection. Public APIs are exposed through scientific
subpackages. See [documentation](docs/index.md) for supported operations and
limitations.

PyEDEL provides a target-agnostic framework for integrating ensemble docking, receptor-resolved molecular representations, and ensemble learning. It supports receptor-level and learner-level aggregation, flexible feature integration, and comparative evaluation of predictive models.

The library maintains explicit scientific data contracts for docking scores, pose geometry, experimental measurements, and learned predictions, preserving their distinct meanings throughout computational workflows.

## Installation

Requires Python 3.14. For development, use Poetry:

```bash
poetry env use python3.14
poetry install
poetry build
```

For use without the source checkout, install the resulting wheel in a separate
Python 3.14 environment. Supply the actual path to the built artifact:

```bash
python -m pip install /path/to/pyedel-0.3.0-py3-none-any.whl
```

The base distribution directly requires NumPy, SciPy, and scikit-learn.
Joblib and threadpoolctl are transitive scikit-learn dependencies.
The optional capabilities declared in `pyproject.toml` are:

| Extra | Direct dependencies | Capability |
| --- | --- | --- |
| `cheminformatics` | RDKit | Molecular descriptors and fingerprints |
| `preparation` | RDKit, Meeko, Dimorphite-DL, ProDy, Gemmi | Molecular preparation |
| `boosting` | XGBoost-CPU, LightGBM | Optional ensemble learners |

Biopython remains a transitive dependency of ProDy in the preparation extra.
Docking engine executables (Vina, AutoDock4, AutoGrid and Vina-GPU) are external
requirements, not Python extras. Install and configure them separately for the
corresponding adapters. The development group contains pytest, Hypothesis,
Ruff, Pyright and coverage. The build backend is poetry-core. Documentation build dependencies are separate from runtime requirements.

Only the extras listed above are supported. Separate research scripts must
declare their own dependencies. The committed Poetry lock records the tested versions;
it does not constrain transitive dependency versions for every wheel consumer.

For development with optional gradient-boosting backends:

```bash
poetry install --extras boosting
```

The extra uses `xgboost-cpu`, the upstream CPU-only distribution. It exposes the
same `xgboost` namespace as the standard wheel. Do not install both distributions
in one environment. Neither backend is imported until a factory creates an
estimator.

See [supported environments and external tools](docs/environments.md) for the
tested installation profiles, platform limits, and native-engine requirements.

## Usage

Start with the [executable examples](examples/README.md), which use synthetic
inputs to demonstrate grouped evaluation planning and two-axis prediction
aggregation. The [documentation](docs/index.md) describes the fitting,
selection, and error-recovery contracts. See the [API reference](docs/api/index.rst)
and [tutorials](docs/tutorials.md). These operations do not by themselves
establish predictive utility or certify the provenance of caller-supplied data.

## Development checks

```bash
poetry run pytest tests/unit -q
poetry check
poetry build
poetry run python tools/ci/check_package.py
git diff --check
```

See [continuous integration](docs/ci.md) for Ruff, strict Pyright, and package
validation. Development changes use a dedicated feature branch and reviewed
pull requests. See [CONTRIBUTING.md](CONTRIBUTING.md).
