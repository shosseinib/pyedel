# PyEDEL documentation

PyEDEL is a target-agnostic Python library for ensemble docking and ensemble
learning. It provides typed molecular and receptor identities, docking adapters,
feature representations, regression and ensemble methods, and leakage-resistant
evaluation. Use it to investigate the predictive utility of receptor-dependent
structural information beyond ligand chemistry.

## Getting started

Start with the [tutorials](tutorials.md) and the [API reference](api/index.rst).
The [repository overview](https://github.com/shosseinib/pyedel/blob/main/README.md)
provides installation context. The tutorials use synthetic inputs and are not
scientific benchmarks.

See [supported environments and external tools](environments.md) for the tested
Python and dependency versions, platform limits, and external executables.

## Methods and support

See [scientific methods](scientific-methods.md) for study design and interpretation,
[troubleshooting](troubleshooting.md) for actionable recovery guidance, and
[citations](citations.md) for citation and reproducibility guidance.

## Scientific contracts

The supported public surface separates normal scientific use from extension
contracts and implementation internals. Result semantics keep these quantities
and identities separate:

- experimental endpoint values and computational predictions
- docking scores and pose-associated metrics
- pose geometry, score, rank, and RMSD metadata
- Vina RMSD-to-best-mode bounds and RMSD to experimental or template structures
- scientific identity and execution provenance

See [Error and recovery semantics](error-recovery.md) for failure, retry,
resume, and manifest behavior.
See [Keyed prediction tensors](prediction-tensor.md) for keyed assembly and
ordered reduction.
See [Context-bound receptor-local regression](receptor-ensemble.md) for the
fitting interface.
See [Grouped nested selection](nested-selection.md) for fold-local candidate
selection and refitting.

The library checks its documented input and execution contracts. Scientific
performance, external validity, and authentic input provenance require
separate evidence. No example establishes universal structural superiority.

## Development documentation

See [continuous integration](ci.md) and
[CONTRIBUTING.md](https://github.com/shosseinib/pyedel/blob/main/CONTRIBUTING.md)
for branch, review, verification, and scientific-software contribution rules.
See [building documentation](documentation-build.md) for the documentation
architecture and local build procedure. Repository links target the main branch;
the API pages reflect the installed version being documented.

```{toctree}
:maxdepth: 2
:caption: Start here

tutorials
environments
```

```{toctree}
:maxdepth: 2
:caption: Reference

api/index
```

```{toctree}
:maxdepth: 1
:caption: Methods and support

scientific-methods
troubleshooting
citations
```

```{toctree}
:maxdepth: 1
:caption: Scientific contracts

error-recovery
prediction-tensor
receptor-ensemble
nested-selection
```

```{toctree}
:maxdepth: 1
:caption: Development

ci
documentation-build
```
