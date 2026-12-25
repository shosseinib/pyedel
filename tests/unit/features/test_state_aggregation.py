import pytest
from pyedel.features.state_aggregation import (
    StateMembership,
    StateVector,
    hierarchical_mean,
    select_minimum_score,
)


def row(h: str, s: str, values: tuple[float, ...], parent: str = "p") -> StateVector:
    return StateVector(
        membership=StateMembership(parent_id=parent, hypothesis_id=h, state_id=s),
        values=values,
    )


def test_unequal_hypothesis_sizes() -> None:
    states = (
        row("a", "s1", (-10.0, 4.0)),
        row("a", "s2", (-8.0, 2.0)),
        row("b", "s3", (-6.0, 0.0)),
    )
    assert hierarchical_mean(states) == (-7.5, 1.5)
    assert hierarchical_mean(tuple(reversed(states))) == (-7.5, 1.5)
    assert select_minimum_score(states, score_index=0) == states[0]


def test_tie_is_deterministic_and_joint() -> None:
    states = (row("a", "s2", (-8.0, -30.0)), row("b", "s1", (-8.0, 15.0)))
    assert select_minimum_score(states, score_index=0).values == (-8.0, 15.0)


@pytest.mark.parametrize(
    "states",
    [
        (),
        (row("a", "s", (1.0,)), row("b", "s", (2.0,))),
        (row("a", "s1", (1.0,)), row("a", "s2", (2.0,), "other")),
        (row("a", "s1", (1.0,)), row("a", "s2", (2.0, 3.0))),
    ],
)
def test_invalid_population(states: tuple[StateVector, ...]) -> None:
    with pytest.raises(ValueError):
        hierarchical_mean(states)


def test_nonfinite_and_bad_score_index() -> None:
    with pytest.raises(ValueError):
        row("a", "s", (float("nan"),))
    with pytest.raises(ValueError):
        select_minimum_score((row("a", "s", (1.0,)),), score_index=1)


def test_context_matrix_only_eligible_blocks() -> None:
    import numpy as np
    from pyedel.data.compounds import CompoundIdentity
    from pyedel.data.constructs import (
        ConstructExtent,
        ConstructIdentity,
        ConstructVariantState,
    )
    from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
    from pyedel.features.representations import FOUNDATION8_V1, LigandFeatureCoordinate
    from pyedel.features.docking_projection import VINA_AFFINITY
    from pyedel.modeling.matrices import ModelingMatrix
    from pyedel.receptors.states import (
        ModificationState,
        ReceptorStateIdentity,
        StructureChainReference,
        StructureCompleteness,
        StructureReference,
    )
    from pyedel.features.state_aggregation import materialize_context_matrix

    p = CompoundIdentity(compound_id="CMPD_000001", preferred_name="fixture")
    target = TargetIdentity(
        target_id="CDK2_P24941_000001",
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=OrganismIdentity(taxonomy_id=9606, scientific_name="Homo sapiens"),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt", value="P24941"
        ),
    )
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=target,
        extent=ConstructExtent.FULL_LENGTH,
        variant_state=ConstructVariantState.WILD_TYPE,
    )
    receptor = ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=construct,
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(namespace="PDB", value="X001"),
            chains=(StructureChainReference(label_asym_id="A", auth_asym_id="A"),),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )
    ligand = ModelingMatrix(
        compounds=(p,),
        coordinates=(
            LigandFeatureCoordinate(
                schema_id=FOUNDATION8_V1.schema_id, term=FOUNDATION8_V1.terms[0]
            ),
        ),
        values=np.asarray([[11.0]]),
    )
    result = materialize_context_matrix(
        ligand=ligand,
        structural_by_pair={
            (p.compound_id, "eligible"): (-8.0,),
            (p.compound_id, "excluded"): (-99.0,),
        },
        compounds=(p,),
        receptors={"eligible": receptor},
        eligible_origins=("eligible",),
        terms=(VINA_AFFINITY,),
        schema_id="fixture_v1",
    )
    assert result.values.tolist() == [[11.0, -8.0]]
    assert result.values.flags.writeable is False
    assert result.coordinate_ids[-1].startswith("RSTATE_000001::")
