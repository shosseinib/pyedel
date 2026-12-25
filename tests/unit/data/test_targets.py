from dataclasses import FrozenInstanceError, fields

import pytest

from pyedel.data.targets import (
    ExternalIdentifier,
    OrganismIdentity,
    TargetIdentity,
)


def _human() -> OrganismIdentity:
    return OrganismIdentity(
        taxonomy_id=9606,
        scientific_name="Homo sapiens",
    )


def _uniprot(
    accession: str = "P24941",
) -> ExternalIdentifier:
    return ExternalIdentifier(
        namespace="UniProt",
        value=accession,
    )


def _cdk2(
    *,
    target_id: str = "CDK2_P24941_000001",
    protein_name: str = "Cyclin-dependent kinase 2",
) -> TargetIdentity:
    return TargetIdentity(
        target_id=target_id,
        canonical_name="CDK2",
        protein_name=protein_name,
        organism=_human(),
        preferred_external_identifier=_uniprot(),
    )


def test_source_faithful_annotations_are_preserved() -> None:
    target = _cdk2()

    assert target.canonical_name == "CDK2"
    assert target.protein_name == "Cyclin-dependent kinase 2"
    assert target.organism.scientific_name == "Homo sapiens"


def test_target_without_uniprot_uses_fallback_shape() -> None:
    target = TargetIdentity(
        target_id="CDK2_000002",
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=_human(),
        preferred_external_identifier=ExternalIdentifier(
            namespace="ChEMBL",
            value="CHEMBL301",
        ),
    )

    assert target.target_id == "CDK2_000002"


def test_uniprot_isoform_syntax_is_preserved() -> None:
    target = TargetIdentity(
        target_id="CDK2_P24941-2_000027",
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=_human(),
        preferred_external_identifier=_uniprot("P24941-2"),
    )

    assert target.preferred_external_identifier == ExternalIdentifier(
        namespace="UniProt",
        value="P24941-2",
    )


@pytest.mark.parametrize("taxonomy_id", [0, -1])
def test_non_positive_taxonomy_id_is_rejected(
    taxonomy_id: int,
) -> None:
    with pytest.raises(ValueError):
        OrganismIdentity(
            taxonomy_id=taxonomy_id,
            scientific_name="Homo sapiens",
        )


@pytest.mark.parametrize(
    "target_id",
    [
        "CDK2_P24941_000000",
        "CDK2_P24941_00001",
        "CDK2_P24941_1000000",
    ],
)
def test_invalid_serial_is_rejected(
    target_id: str,
) -> None:
    with pytest.raises(ValueError):
        TargetIdentity(
            target_id=target_id,
            canonical_name="CDK2",
            protein_name="Cyclin-dependent kinase 2",
            organism=_human(),
            preferred_external_identifier=_uniprot(),
        )


def test_target_id_must_match_canonical_name() -> None:
    with pytest.raises(ValueError):
        TargetIdentity(
            target_id="PDPK1_P24941_000001",
            canonical_name="CDK2",
            protein_name="Cyclin-dependent kinase 2",
            organism=_human(),
            preferred_external_identifier=_uniprot(),
        )


def test_duplicate_additional_identifiers_are_rejected() -> None:
    with pytest.raises(ValueError):
        TargetIdentity(
            target_id="CDK2_P24941_000001",
            canonical_name="CDK2",
            protein_name="Cyclin-dependent kinase 2",
            organism=_human(),
            preferred_external_identifier=_uniprot(),
            external_identifiers=(
                ExternalIdentifier(
                    namespace="NCBI_Gene",
                    value="1017",
                ),
                ExternalIdentifier(
                    namespace="ncbi_gene",
                    value="1017",
                ),
            ),
        )


def test_preferred_identifier_cannot_be_repeated() -> None:
    with pytest.raises(ValueError):
        TargetIdentity(
            target_id="CDK2_P24941_000001",
            canonical_name="CDK2",
            protein_name="Cyclin-dependent kinase 2",
            organism=_human(),
            preferred_external_identifier=_uniprot(),
            external_identifiers=(
                ExternalIdentifier(
                    namespace="uniprot",
                    value="P24941",
                ),
            ),
        )


def test_uniprot_is_preferred_when_present() -> None:
    with pytest.raises(ValueError):
        TargetIdentity(
            target_id="CDK2_000001",
            canonical_name="CDK2",
            protein_name="Cyclin-dependent kinase 2",
            organism=_human(),
            preferred_external_identifier=ExternalIdentifier(
                namespace="ChEMBL",
                value="CHEMBL301",
            ),
            external_identifiers=(_uniprot(),),
        )


def test_equality_is_governed_by_target_id() -> None:
    original = _cdk2()

    updated_annotation = _cdk2(
        protein_name="Updated CDK2 annotation",
    )

    assert original == updated_annotation
    assert hash(original) == hash(updated_annotation)


def test_same_external_reference_does_not_imply_equality() -> None:
    first = _cdk2(
        target_id="CDK2_P24941_000001",
    )
    second = _cdk2(
        target_id="CDK2_P24941_000002",
    )

    assert first != second


def test_target_identity_is_immutable() -> None:
    target = _cdk2()

    with pytest.raises(FrozenInstanceError):
        setattr(
            target,
            "protein_name",
            "Another annotation",
        )


def test_target_identity_contains_only_current_scope_fields() -> None:
    assert {item.name for item in fields(TargetIdentity)} == {
        "target_id",
        "canonical_name",
        "protein_name",
        "organism",
        "preferred_external_identifier",
        "external_identifiers",
    }


def test_surrounding_whitespace_is_rejected() -> None:
    with pytest.raises(ValueError):
        ExternalIdentifier(
            namespace=" UniProt",
            value="P24941",
        )
