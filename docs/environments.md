# Supported environments and external tools

The installation requirements and tested environments below apply to
`pyedel 0.3.0`. Other environments require independent compatibility
checks.

## Python and operating systems

The package declares `Requires-Python: >=3.14,<3.15`. Use CPython 3.14.
Python 3.13 and earlier, Python 3.15 and later, and alternative interpreters
are outside the current tested contract. The wheel has a pure-Python
`py3-none-any` tag; native dependencies still need compatible platform builds.

| Environment | Evidence and limits |
| --- | --- |
| Ubuntu 24.04, Python 3.14 | Tested in CI with Poetry 2.5.1 and all extras: unit tests, strict typing, lint and package integrity. |
| Linux workstation, CPython 3.14.10 | Five wheel installation profiles and both examples per profile tested. Clean core sdist installation, imports, dependency checks and examples tested. This is not a general Linux compatibility claim. |
| Other Linux distributions, Windows, macOS, alternative architectures | No general compatibility claim. Availability of native wheels, external binaries and drivers must be checked independently. |

Use [CI documentation](ci.md) for the developer procedure. The Poetry lock
records a tested dependency set, not a promise that every allowed combination
of versions or platforms works. For installed distributions, pip resolves the
metadata requirements unless the consumer supplies explicit constraints.

## Installation profiles

The following direct dependencies and tested versions are from the committed
lock and isolated wheel installation tests.

| Profile | Direct dependencies (tested versions) |
| --- | --- |
| Core | NumPy 2.3.3, scikit-learn 1.7.2 |
| `cheminformatics` | Core + RDKit 2026.3.6 |
| `preparation` | Core + RDKit 2026.3.6, Meeko 0.8.0, Dimorphite-DL 2.1.0, ProDy 2.6.1, Gemmi 0.7.5 |
| `boosting` | Core + XGBoost-CPU 3.4.1, LightGBM 4.7.0 |
| All extras | Union of the three extras and core |

SciPy is a direct dependency. Joblib and threadpoolctl enter through scikit-learn. Biopython enters
through ProDy. They are not direct PyEDEL requirements. `xgboost-cpu` provides
the `xgboost` import namespace; do not install the standard `xgboost`
distribution alongside it in the same environment. The boosting profile does
not require a GPU. The preparation extra includes Python tools, not docking
engine binaries. Only the listed installation profiles are supported.

For developer use, `poetry install --all-extras` installs the locked extras.
For consumers, build locally and use the exact wheel path (substitute the
actual path). For example, in a separate Python 3.14 environment:

```bash
python -m pip install '/path/to/pyedel-0.3.0-py3-none-any.whl[preparation]'
python -m pip check
```

See the [installation overview](https://github.com/shosseinib/pyedel/blob/main/README.md#installation) and
[tutorials](tutorials.md). Core public imports and the two synthetic
examples do not require docking executables or optional chemistry packages.
Invoking optional features requires the corresponding extra.

## External docking and grid executables

These tools are installed and configured separately. Installing PyEDEL or an
extra does not download them, select their scoring functions, or establish
compatibility of an arbitrary binary. Record the actual engine identity,
version and executable digest, and the scoring configuration used in each
study. Use absolute paths where required by the runtime contracts. Never
substitute a different executable solely because its name is similar.

| Tool | PyEDEL boundary | Evidence and limitations |
| --- | --- | --- |
| AutoDock Vina | `pyedel.docking.create_vina_adapter`, executable and context root supplied explicitly | Source-format reference: 1.2.7. Controlled execution and parser tests cover the adapter. Verify compatibility for other versions and scoring configurations. |
| AutoDock4 | `pyedel.docking.create_autodock4_adapter`, native DPF/DLG workflow | Controlled adapter tests and limited native execution tests. No general version range is certified. Record the actual binary and parameters. |
| AutoGrid | Native GPF, FLD and map generation/validation boundary | AutoGrid 4.2.6 was tested for the 1TOW/CRZ system. Validate grid generation for other systems and configurations. |
| Vina-GPU | Restricted execution path with executable/cache identity and digest | Sampling limitations apply. This is not a general GPU backend. OpenCL devices, drivers and Vina-GPU builds are not assumed interchangeable. |

The Vina 1.2 paper describes multiple scoring and docking capabilities. Their
availability upstream does not imply that every configuration is supported by
PyEDEL. See [Eberhardt et al. (2021)](https://doi.org/10.1021/acs.jcim.1c00203).
For the package installation metadata contract, see the
[Python packaging core metadata specification](https://packaging.python.org/en/latest/specifications/core-metadata/).

Before a real run, confirm the executable identity, accessible input and output
locations, preparation provenance, compatible atom types and scoring/parameter
configuration. Use the existing adapter and preflight contracts rather than
silently falling back to another engine. See
[error and recovery semantics](error-recovery.md). External-tool test skips are
not successful native-engine executions. Passing installation and controlled
software tests does not establish pose validity or predictive utility.
