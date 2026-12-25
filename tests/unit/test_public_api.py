"""Contract tests for the intentional package-level public API."""

from __future__ import annotations

import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pyedel


_EXPECTED_EXPORTS = {
    "pyedel.data": {
        "AssayIdentity",
        "CompoundIdentity",
        "ConstructIdentity",
        "ExperimentalMeasurement",
        "ExperimentalObservation",
        "TargetIdentity",
    },
    "pyedel.receptors": {
        "ReceptorStateIdentity",
        "StructureChainReference",
        "StructureReference",
    },
    "pyedel.docking": {
        "DockingAdapter",
        "DockingAdapterFactory",
        "DockingStudyPlan",
        "ExecutionPolicy",
        "ResourceBudget",
        "RuntimeConfig",
        "RuntimePaths",
        "VinaParameters",
        "create_autodock4_adapter",
        "create_docking_adapter",
        "create_vina_adapter",
    },
    "pyedel.features": {
        "FOUNDATION8_V1",
        "FeatureSchema",
        "LigandFeatureVector",
        "project_rdkit_foundation8",
        "project_vina_affinity",
    },
    "pyedel.modeling": {
        "FoldPlan",
        "RandomForestRegressorFactory",
        "RegressionTarget",
        "fit_stacking_regressor",
        "fit_super_learner",
    },
    "pyedel.evaluation": {
        "MetricSpec",
        "NestedEvaluationPlan",
        "build_grouped_fold_plan",
        "decompose_fold_scores",
    },
}


_RETIRED_LEGACY_MODULES = {
    "pyedel.data.adddeltag",
    "pyedel.data.csv_to_dataframe",
    "pyedel.data.mergefeatures",
    "pyedel.data.split_xml",
    "pyedel.data.tsv_to_csv",
    "pyedel.data.xml_reader",
    "pyedel.data.xml_to_dataframe",
    "pyedel.docking.ensembledocking",
    "pyedel.features.dockingfeatures",
    "pyedel.features.ligandfeatures",
    "pyedel.modeling.adaboost",
    "pyedel.modeling.blending",
    "pyedel.modeling.stacking",
    "pyedel.modeling.xgboost",
    "pyedel.prep.add_hydrogen",
    "pyedel.prep.addgaps",
    "pyedel.prep.build",
    "pyedel.prep.createmodellerscript",
    "pyedel.prep.loopmodel",
    "pyedel.prep.minimize",
    "pyedel.prep.missing_1",
    "pyedel.prep.modeller",
    "pyedel.receptors.createalignment",
    "pyedel.receptors.extractchaina",
    "pyedel.receptors.extractmissings",
    "pyedel.receptors.extractseq",
    "pyedel.receptors.makealis",
    "pyedel.receptors.mintopdb",
    "pyedel.receptors.modifyalis",
    "pyedel.receptors.movepdbs",
    "pyedel.receptors.moveshortsequences",
    "pyedel.receptors.pdb_process",
    "pyedel.receptors.removealignedname",
}

_FORBIDDEN_EXPORTS = {
    "pyedel.data": {
        "csv_to_dataframe",
        "mergefeatures",
        "split_xml",
        "xml_reader",
    },
    "pyedel.receptors": {
        "createalignment",
        "movepdbs",
        "pdb_process",
    },
    "pyedel.docking": {
        "AutoDock4DlgOutput",
        "AutoDock4ResultContextManifest",
        "VinaPdbqtOutput",
        "VinaResultContextManifest",
        "parse_autodock4_dlg",
        "parse_vina_pdbqt",
    },
    "pyedel.features": {
        "dockingfeatures",
        "ligandfeatures",
    },
    "pyedel.modeling": {
        "adaboost",
        "blending",
        "stacking",
        "xgboost",
    },
}


def test_root_package_remains_intentionally_narrow() -> None:
    assert pyedel.__all__ == ["__version__"]


def test_scientific_subpackages_expose_curated_supported_symbols() -> None:
    for module_name, expected in _EXPECTED_EXPORTS.items():
        module = importlib.import_module(module_name)
        exported = set(module.__all__)
        assert expected <= exported
        assert len(module.__all__) == len(exported)


def test_legacy_and_engine_internal_names_are_not_package_exports() -> None:
    for module_name, forbidden in _FORBIDDEN_EXPORTS.items():
        module = importlib.import_module(module_name)
        exported = set(module.__all__)
        assert exported.isdisjoint(forbidden)


def test_retired_legacy_modules_are_outside_installed_package_surface() -> None:
    for module_name in sorted(_RETIRED_LEGACY_MODULES):
        assert importlib.util.find_spec(module_name) is None


def test_features_base_import_does_not_eagerly_require_rdkit() -> None:
    script = (
        "import sys; from pyedel.features import *; "
        "assert 'rdkit' not in sys.modules; "
        "assert 'pyedel.features.rdkit_projection' not in sys.modules"
    )
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
    )


def test_docking_public_namespace_is_runtime_self_contained() -> None:
    from pyedel.docking import (
        RuntimeConfig,
        RuntimePaths,
        create_vina_adapter,
    )

    runtime = RuntimeConfig(
        paths=RuntimePaths(
            work_root=Path("/tmp/pyedel-work"),
            output_root=Path("/tmp/pyedel-output"),
        )
    )
    adapter = create_vina_adapter(
        executable=Path("/opt/vina"),
        context_root=Path("/tmp/pyedel-context"),
        version="1.2.7",
    )

    assert runtime.resources.max_external_processes == 1
    assert adapter.engine.name == "AutoDock Vina"


def test_representative_supported_imports_resolve() -> None:
    from pyedel.data import CompoundIdentity
    from pyedel.docking import VinaParameters
    from pyedel.evaluation import decompose_fold_scores
    from pyedel.features import build_early_fusion_view
    from pyedel.modeling import RandomForestRegressorFactory

    assert CompoundIdentity.__name__ == "CompoundIdentity"
    assert VinaParameters.__name__ == "VinaParameters"
    assert callable(decompose_fold_scores)
    assert callable(build_early_fusion_view)
    assert RandomForestRegressorFactory.__name__ == "RandomForestRegressorFactory"
