"""Reduce synthetic predictions from two receptors and two learner members."""

from itertools import product
from math import isclose

from pyedel.data import (
    CompoundIdentity,
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
    ExternalIdentifier,
    OrganismIdentity,
    TargetIdentity,
)
from pyedel.modeling import (
    FittedLearnerIdentity,
    PredictionCell,
    PredictionTensor,
    uniform_mean,
)
from pyedel.receptors import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


def main() -> None:
    # Synthetic identity records, not experimentally identified structures.
    parents = tuple(
        CompoundIdentity(compound_id=f"CMPD_{i:06d}", preferred_name=f"compound {i}")
        for i in (1, 2)
    )
    target = TargetIdentity(
        target_id="TOY_P00001_000001",
        canonical_name="TOY",
        protein_name="Toy protein",
        organism=OrganismIdentity(taxonomy_id=9606, scientific_name="Homo sapiens"),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt", value="P00001"
        ),
    )
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=target,
        extent=ConstructExtent.FULL_LENGTH,
        variant_state=ConstructVariantState.WILD_TYPE,
    )
    receptors = tuple(
        ReceptorStateIdentity(
            receptor_state_id=f"RSTATE_{i:06d}",
            construct=construct,
            structure_reference=StructureReference(
                structure_identifier=ExternalIdentifier(
                    namespace="fixture_structure", value=f"synthetic_receptor_{i}"
                ),
                chains=(StructureChainReference(label_asym_id="A", auth_asym_id="A"),),
            ),
            completeness=StructureCompleteness.UNKNOWN,
            modification_state=ModificationState.UNKNOWN,
        )
        for i in (1, 2)
    )
    members = tuple(FittedLearnerIdentity(f"learner_{i}") for i in (1, 2))
    # Ordered by parent, receptor, and member. No estimator is fitted here.
    supplied = (5.0, 7.0, 6.0, 8.0, 4.0, 6.0, 5.0, 7.0)
    context = "synthetic_context"
    cells = tuple(
        PredictionCell(context, parent, receptor, member, value)
        for (parent, receptor, member), value in zip(
            product(parents, receptors, members), supplied, strict=True
        )
    )
    tensor = PredictionTensor(
        context_id=context,
        parents=parents,
        receptors=receptors,
        members=members,
        cells=reversed(cells),
    )
    predictions = tensor.reduce_receptors(uniform_mean).reduce(uniform_mean)
    reverse = tensor.reduce_learners(uniform_mean).reduce(uniform_mean)
    assert tuple(predictions) == parents
    for parent, expected in zip(parents, (6.5, 5.5), strict=True):
        assert isclose(predictions[parent], expected, rel_tol=0.0, abs_tol=1e-12)
        assert isclose(reverse[parent], expected, rel_tol=0.0, abs_tol=1e-12)
        print(f"{parent.compound_id}: {predictions[parent]:.2f}")


if __name__ == "__main__":
    main()
