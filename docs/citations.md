# Citations and reproducibility

## Cite PyEDEL

Identify the software as **PyEDEL** (Python package `pyedel`). Cite the exact
version used and, for a development build, its source commit. Include the
[repository URL](https://github.com/shosseinib/pyedel). Use a version-specific
archived software DOI when one is available and verified for that version.
Do not cite an unrelated paper as the software's publication or invent a DOI.

A development-version citation can use the following fields:

- Software: PyEDEL.
- Version: the installed distribution version.
- Revision: the full source commit used to build the distribution.
- Source: https://github.com/shosseinib/pyedel.
- Access date: the date on which the cited revision was retrieved.

Retrieve the installed version with `importlib.metadata.version("pyedel")`.
The distribution version alone does not distinguish every development commit.
Record the source revision at build time and retain the distribution SHA-256.

## Methodological references

These papers provide scientific and statistical context for the methods; they
are not claims of PyEDEL's own predictive performance.

1. Mohammadi S, Narimani Z, Ashouri M, Firouzi R, Karimi-Jafari MH (2022).
   Ensemble learning from ensemble docking: revisiting the optimum ensemble
   size problem. *Scientific Reports* 12, 410.
   [doi:10.1038/s41598-021-04448-5](https://doi.org/10.1038/s41598-021-04448-5).
   Receptor-conformation selection and ensemble learning over docking features.
2. Varma S, Simon R (2006). Bias in error estimation when using cross-validation
   for model selection. *BMC Bioinformatics* 7, 91.
   [doi:10.1186/1471-2105-7-91](https://doi.org/10.1186/1471-2105-7-91).
   Separating model selection from performance estimation with nested validation.

Cite the actual external docking engines, preparation tools, feature methods,
learning algorithms, structures and datasets used in the study, in addition to
PyEDEL. Use method-specific references and versions rather than citing every
optional backend. Related references appear in
[supported environments](environments.md), [receptor-local regression](receptor-ensemble.md),
[keyed prediction tensors](prediction-tensor.md) and [grouped nested selection](nested-selection.md).

## Report the computational study

For reproducibility, retain the input identities and experimental source records,
preparation policy, receptor-state and eligibility records, execution parameters,
engine and artifact identities, feature schemas, exclusions, frozen folds,
estimator configurations, seeds, aligned predictions and metric definitions.
Describe which decisions were made before assessment and which analyses are
exploratory. Report limitations and uncertainty alongside performance estimates.

Use [scientific methods](scientific-methods.md) for the separation between
software contracts and scientific evidence. A citation does not substitute for
validation of the actual data, computational settings or reported conclusion.
