# Dependency license review

PyEDEL is distributed under MIT. This review concerns `0.3.0.dev0` and the dependency declarations and observed environments identified below. It does not change any license, dependency constraint, scientific method or distribution policy.
The developer and documentation environment inventories and dependency-license inventory retain the original 0.3.0.dev0 observations. The project SBOM identifies the 0.3.0 candidate with the same locked dependency set.

## Scope and reproducibility

- Source commit: `6e60f2a71c5f883a1c84518fe86dab8feb999087`. Lock Git blob: `f0db6817eed89a0bdfcedda549b919b4bc01b904`.
- `sbom.cdx.json`: CycloneDX 1.6, 31 locked distributions and the PyEDEL root. Union of all declared extras, development groups and platform markers, **not** an installed environment. The generator's temporary Poetry projection mapped the PEP 621 declarations to its legacy input format. The tracked manifest was not modified.
- `developer-environment.cdx.json`: 48 observed Python distributions, including PyEDEL. Nineteen identities are outside the lock, including the project itself. It is not a clean resolved release environment.
- `docs-environment.cdx.json`: 52 observed Python distributions, including the previously installed PyEDEL wheel. It is not a Read the Docs build or a fresh release installation.
- Both environment BOMs omit one workstation-local distribution URL each. All component identities and graph references are preserved. The wheel hash from the omitted documentation URL is retained in `dependency-licenses.json`. The original receipts remain private.
- `dependency-licenses.json`: 81 unique name/version identities across the three inventories. SPDX identifiers describe the primary package license where supported. The lock BOM itself retains the original generator output, without inferred license fields.

The observed interpreter was CPython 3.14.10. The isolated generator was CycloneDX Python 7.4.0. Collection used schema validation; graph edges represent the generator's dependency inventory, not evaluated platform-specific dependency resolution. The environment metadata and license notices are from installed distributions, not proof for every artifact in the lock. Colorama and win32-setctime were not installed in the developer environment. Their release metadata was matched to at least one locked artifact hash, not to inspected license contents.

## Distribution assessment

The project wheel is a pure Python package with its own MIT notice and dependency metadata. It does not bundle the installed dependency environments or separately installed docking engines. No conflict with retaining MIT for the present package-only distribution model was identified in the reviewed evidence. This is a bounded engineering assessment, not legal certification or approval to redistribute the environments.

When redistributing third-party components, preserve required copyright, license and NOTICE material. Apache-licensed components have their own notice and patent terms. MPL-covered files retain their applicable file-level obligations. LGPL/GPL-covered libraries and programs require separate attention to corresponding source, modification, linking and redistribution terms as applicable. In particular, do not treat NumPy, SciPy, scikit-learn, RDKit, Pillow, ProDy or XGBoost-CPU's primary package license as a complete description of their bundled components. GNU runtime libraries, image libraries, fonts and other vendored code are present in observed environments. The collected native filenames do not constitute a complete native, OS, npm, driver or binary-license inventory.

Meeko's collected license file is LGPL version 2.1, but the version-selection evidence does not justify an exact `-only` or `-or-later` assertion. Biopython has its own license with some dual-licensed files. Docutils has mixed terms. A missing exact expression or missing notice is recorded as such, not converted to MIT or a guessed SPDX expression. Five Sphinx extension notices were not captured; their classifiers indicate the BSD family only. These are development/documentation evidence limitations, not a basis for a blanket distribution claim.

A future bundled binary, container, prebuilt environment, or hosted static documentation redistribution requires review of that actual artifact, its notices, all included third-party components, and any source availability obligations. Data and model redistribution rights are independent of software licenses. This review is not a vulnerability assessment.

## Locked distributions

| Distribution | Version | Primary SPDX / evidence | Groups |
| --- | --- | --- | --- |
| biopython | 1.85 | Unasserted (see inventory) | main |
| colorama | 0.4.6 | Unasserted (see inventory) | main, dev |
| coverage | 7.16.2 | Apache-2.0 | dev |
| dimorphite-dl | 2.1.0 | Apache-2.0 | main |
| gemmi | 0.7.5 | MPL-2.0 | main |
| hypothesis | 6.168.2 | MPL-2.0 | dev |
| iniconfig | 2.3.0 | MIT | dev |
| joblib | 1.5.2 | BSD-3-Clause | main |
| lightgbm | 4.7.0 | MIT | main |
| loguru | 0.7.2 | MIT | main |
| meeko | 0.8.0 | Unasserted (see inventory) | main |
| narwhals | 2.29.0 | MIT | main |
| nodeenv | 1.12.0 | BSD-3-Clause | dev |
| numpy | 2.3.3 | BSD-3-Clause | main |
| packaging | 25.0 | Apache-2.0 OR BSD-2-Clause | dev |
| pillow | 11.3.0 | MIT-CMU | main |
| pluggy | 1.6.0 | MIT | dev |
| prody | 2.6.1 | MIT | main |
| pygments | 2.19.2 | BSD-2-Clause | dev |
| pyparsing | 3.1.1 | MIT | main |
| pyright | 1.1.412 | MIT | dev |
| pytest | 8.4.2 | MIT | dev |
| rdkit | 2026.3.6 | BSD-3-Clause | main |
| ruff | 0.15.20 | MIT | dev |
| scikit-learn | 1.7.2 | BSD-3-Clause | main |
| scipy | 1.16.2 | BSD-3-Clause | main |
| sortedcontainers | 2.4.0 | Apache-2.0 | dev |
| threadpoolctl | 3.6.0 | BSD-3-Clause | main |
| typing-extensions | 4.16.0 | PSF-2.0 | dev |
| win32-setctime | 1.2.1 | MIT | main |
| xgboost-cpu | 3.4.1 | Apache-2.0 | main |

See `dependency-licenses.json` for environment-specific observations, notice digests, unresolved expressions and native binary counts. See [external tools](external-tools.md) for executable licensing boundaries. Reassess the BOM after dependency changes and before release.

Reference: [SPDX License List](https://spdx.org/licenses/).
