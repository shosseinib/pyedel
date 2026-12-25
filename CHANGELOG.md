# Changelog

All notable changes to PyEDEL will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project intends to follow [Semantic Versioning](https://semver.org/).

## [Unreleased]
## [0.3.0]

- Prepared the versioned distribution, citation metadata, API documentation,
  and installed-package examples.

### Earlier development history

### Added

- Initial `src/pyedel` package layout.
- Initial ensemble-docking and ensemble-learning modules.
- Immutable target, compound, construct, receptor-state, pose, docking-result,
  execution/failure/provenance, runtime-configuration, and run-manifest
  semantic contracts.
- Generic docking-adapter boundary with typed engine-parameter support.
- AutoDock Vina typed configuration, pure execution planning, execution and
  provenance capture, source-faithful single-ligand PDBQT parsing, explicit
  atom mapping, pure result assembly, and PDBQT result-loader integration.
- Engine-independent `PoseMetricTerm` and `PoseMetric` contracts; Vina RMSD
  lower/upper bounds are durably preserved as pose metrics from the best Vina
  mode rather than being mislabeled as docking scores.
- AutoDock4 typed planning, effectful execution/provenance, source-faithful DLG parsing, explicit rigid-receptor result assembly / loader integration, and concrete result-context resolution / adapter closure.
- Docking-study orchestration contracts with pure resume classification, bounded preflight-aware execution, explicit retry/recovery policy, retry lineage, immutable append-only run-manifest accumulation, and deterministic versioned `RunManifest` persistence/reload across process boundaries.
- Typed immutable scientific-representation contracts for ligand-only and receptor-dependent evidence, including `foundation8_v1`, `legacy14_v1`, explicit representation provenance, deterministic early-fusion coordinates, receptor-expert views, and explicit receptor-subspace views without extraction or model fitting.
- Engineered unit-test suite for the current semantic/runtime/Vina/AutoDock4/representation core; the
  current unit suite contains 812 passing tests.

### Changed

- Renamed the project and import namespace from the historical `pywedel` name
  to PyEDEL and `pyedel`.
- Development follows Functional Core + Imperative Shell with strong gradual
  static typing, immutable domain values, explicit provenance, and exact
  scientific-semantic separation.
- Implementation Git workflow now requires a synchronized `main`, feature
  branch creation before staging/commit, exact-file staging, explicit branch
  push, Pull Request + squash merge, branch cleanup, and final `0 0`
  `main...origin/main` audit.
- Synthetic fixtures that encode external scientific/file-format behavior are
  subordinate to authoritative sources and must be checked against official
  documentation, matching upstream source, or equivalent primary evidence.

### Current development gate

- Phase 3 core continuation after merge closure of the representation-domain contracts; the current next workstream is representation extractors/projections (supplied foundation data, RDKit ligand features, AutoDock4 foundation-compatible structural features, and Vina source-native structural features), followed by Ensemble Learning, evaluation contracts, public-API closure, and the final Phase 3 exit-gate audit.

[Unreleased]: https://github.com/shosseinib/pyedel/commits/main
