"""Tests for explicit receptor selection and plan-set uniqueness."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest

from pyedel.data.targets import ExternalIdentifier
from pyedel.evaluation.assignments import FoldAssignment, MemberAssignment
from pyedel.receptors.execution import (
    ChainExecutionKey,
    ContextChainRecordKey,
    StructuralExecutionPlan,
    StructuralExecutionPlanSet,
    chain_execution_keys,
    context_chain_record_keys,
    plan_chain_structural_execution,
    plan_structural_execution,
)
from pyedel.receptors.leakage import (
    CocrystalLigandLinkage,
    EvaluationContext,
    ReceptorDerivative,
    ReceptorEligibilityPolicy,
    ReceptorEligibilitySet,
    ReceptorOrigin,
    StructureLeakageError,
    build_context_eligibility,
)


OUTER = ("fold_01", "fold_02", "fold_03")
INNER = ("fold_01", "fold_02")


def _origin(name: str) -> ReceptorOrigin:
    return ReceptorOrigin(
        structure_identifier=ExternalIdentifier(namespace="pdb_entry", value=name),
        chain_identifiers=(
            ExternalIdentifier(namespace="structure_chain", value=f"{name}A"),
        ),
        aliases=(
            ExternalIdentifier(namespace="legacy_label", value=f"{name.lower()}a"),
        ),
    )


def _assignment() -> FoldAssignment:
    """Build a three-fold assignment where L136/L202 share a component."""
    assignments: list[MemberAssignment] = []
    components = {
        "L136": "group_a",
        "L202": "group_a",
        "L7": "group_b",
        "L8": "group_c",
        "L9": "group_d",
        "L10": "group_e",
        "L11": "group_f",
        "L12": "group_g",
        "L13": "group_h",
    }
    outer_of = {
        "L136": "fold_01",
        "L202": "fold_01",
        "L7": "fold_02",
        "L8": "fold_02",
        "L9": "fold_03",
        "L10": "fold_03",
        "L11": "fold_03",
        "L12": "fold_01",
        "L13": "fold_02",
    }
    # Cycle the inner placement so every (outer, inner) context validates at
    # least one compound, as the real grouped plan does.
    step = {
        "L136": 0,
        "L202": 1,
        "L7": 0,
        "L8": 1,
        "L9": 0,
        "L10": 1,
        "L11": 0,
        "L12": 1,
        "L13": 0,
    }
    for ligand, component_id in sorted(components.items()):
        outer = outer_of[ligand]
        others = sorted(set(OUTER) - {outer})
        inner = tuple(
            (context, INNER[(index + step[ligand]) % len(INNER)])
            for index, context in enumerate(others)
        )
        assignments.append(
            MemberAssignment(
                compound_id=f"CMPD_{int(ligand[1:]):06d}",
                component_id=component_id,
                outer_fold_id=outer,
                inner_fold_ids=tuple(sorted(inner)),
            )
        )
    return FoldAssignment(
        plan_id="test_plan",
        seed=20261108,
        assignments=tuple(sorted(assignments, key=lambda item: item.compound_id)),
    )


def _linkage(origin: ReceptorOrigin, ligand: str) -> CocrystalLigandLinkage:
    return CocrystalLigandLinkage(
        origin=origin,
        component_identifier=ExternalIdentifier(
            namespace="chemical_component", value="OLO"
        ),
        component_role="ligand",
        ligand_identifier=ExternalIdentifier(namespace="ligand", value=ligand),
    )


def _members() -> dict[str, tuple[str, ...]]:
    return {
        "group_a": ("L136", "L202"),
        "group_b": ("L7",),
        "group_c": ("L8",),
    }


def _make_eligibility(
    origins: tuple[ReceptorOrigin, ...],
    derivatives: tuple[ReceptorDerivative, ...] = (),
    linkage_ligand: str = "L136",
) -> ReceptorEligibilitySet:
    return build_context_eligibility(
        policy=ReceptorEligibilityPolicy(policy_id="t8_context_wide_v1"),
        assignment=_assignment(),
        linkages=(_linkage(origins[0], linkage_ligand),),
        component_members=_members(),
        origins=origins,
        derivatives=derivatives,
    )


def _eligibility() -> ReceptorEligibilitySet:
    return _make_eligibility((_origin("1B38"), _origin("2C5O")))


def _pool():
    return (
        ExternalIdentifier(namespace="pdb_entry", value="1B38"),
        ExternalIdentifier(namespace="pdb_entry", value="2C5O"),
    )


def _context(outer: str = "fold_02") -> EvaluationContext:
    return EvaluationContext(outer_fold_id=outer)


def test_receptor_of_is_required() -> None:
    # Deliberately violate the static call contract to check runtime rejection.
    untyped_call = cast(
        Callable[..., StructuralExecutionPlan], plan_structural_execution
    )
    with pytest.raises(TypeError, match="receptor_of"):
        untyped_call(
            plan_id="explicit_plan",
            eligibility=_eligibility(),
            context=_context(),
            compound_ids=("CMPD_000001",),
            receptor_pool=_pool(),
        )


def test_missing_receptor_mapping_fails() -> None:
    with pytest.raises(ValueError, match="non-empty mapping"):
        plan_structural_execution(
            plan_id="explicit_plan",
            eligibility=_eligibility(),
            context=_context(),
            compound_ids=("CMPD_000001",),
            receptor_pool=_pool(),
            receptor_of={},
        )


def test_partial_receptor_mapping_fails() -> None:
    with pytest.raises(ValueError, match="must cover exactly"):
        plan_structural_execution(
            plan_id="explicit_plan",
            eligibility=_eligibility(),
            context=_context(),
            compound_ids=("CMPD_000001", "CMPD_000002"),
            receptor_pool=_pool(),
            receptor_of={
                "CMPD_000001": ExternalIdentifier(namespace="pdb_entry", value="1B38")
            },
        )


def test_explicit_receptor_is_not_first_eligible() -> None:
    plan = plan_structural_execution(
        plan_id="explicit_plan",
        eligibility=_eligibility(),
        context=_context(),
        compound_ids=("CMPD_000001",),
        receptor_pool=_pool(),
        receptor_of={
            "CMPD_000001": ExternalIdentifier(namespace="pdb_entry", value="2C5O")
        },
    )
    assert plan.requests[0].clearance.receptor.value == "2C5O"


def test_receptor_outside_pool_fails() -> None:
    with pytest.raises(StructureLeakageError, match="not eligible in this context"):
        plan_structural_execution(
            plan_id="explicit_plan",
            eligibility=_eligibility(),
            context=_context(),
            compound_ids=("CMPD_000001",),
            receptor_pool=(ExternalIdentifier(namespace="pdb_entry", value="1B38"),),
            receptor_of={
                "CMPD_000001": ExternalIdentifier(namespace="pdb_entry", value="2C5O")
            },
        )


def test_plan_set_rejects_duplicate_plan_context() -> None:
    plan = plan_structural_execution(
        plan_id="explicit_plan",
        eligibility=_eligibility(),
        context=_context(),
        compound_ids=("CMPD_000001",),
        receptor_pool=_pool(),
        receptor_of={
            "CMPD_000001": ExternalIdentifier(namespace="pdb_entry", value="1B38")
        },
    )
    with pytest.raises(ValueError, match="must not repeat"):
        StructuralExecutionPlanSet(plans=(plan, plan))


def test_plan_set_accepts_unique_plans_and_is_deterministic() -> None:
    plan = plan_structural_execution(
        plan_id="explicit_plan",
        eligibility=_eligibility(),
        context=_context(),
        compound_ids=("CMPD_000001",),
        receptor_pool=_pool(),
        receptor_of={
            "CMPD_000001": ExternalIdentifier(namespace="pdb_entry", value="1B38")
        },
    )
    other = plan_structural_execution(
        plan_id="second_plan",
        eligibility=_eligibility(),
        context=_context(),
        compound_ids=("CMPD_000001",),
        receptor_pool=_pool(),
        receptor_of={
            "CMPD_000001": ExternalIdentifier(namespace="pdb_entry", value="1B38")
        },
    )
    plan_set = StructuralExecutionPlanSet(plans=(plan, other))
    assert (
        plan_set.fingerprint()
        == StructuralExecutionPlanSet(plans=(plan, other)).fingerprint()
    )


def _chain_pool():
    return (
        ExternalIdentifier(namespace="structure_chain", value="1B38A"),
        ExternalIdentifier(namespace="structure_chain", value="2C5OA"),
    )


def test_chain_plan_expands_every_compound_chain_pair_once() -> None:
    plan = plan_chain_structural_execution(
        plan_id="chain_plan",
        eligibility=_eligibility(),
        context=_context(),
        compound_ids=("CMPD_000007", "CMPD_000008"),
        receptor_pool=_chain_pool(),
        origin_of_chain={
            "1B38A": ExternalIdentifier(namespace="pdb_entry", value="1B38"),
            "2C5OA": ExternalIdentifier(namespace="pdb_entry", value="2C5O"),
        },
    )

    assert len(plan.requests) == 4
    assert {
        (request.compound.compound_id, request.chain_id) for request in plan.requests
    } == {
        ("CMPD_000007", "1B38A"),
        ("CMPD_000007", "2C5OA"),
        ("CMPD_000008", "1B38A"),
        ("CMPD_000008", "2C5OA"),
    }
    assert len({request.request_id for request in plan.requests}) == 4


def test_chain_execution_keys_are_deterministic_and_unique() -> None:
    plan = plan_chain_structural_execution(
        plan_id="chain_plan",
        eligibility=_eligibility(),
        context=_context(),
        compound_ids=("CMPD_000008", "CMPD_000007"),
        receptor_pool=_chain_pool(),
        origin_of_chain={
            "1B38A": ExternalIdentifier(namespace="pdb_entry", value="1B38"),
            "2C5OA": ExternalIdentifier(namespace="pdb_entry", value="2C5O"),
        },
    )

    keys = chain_execution_keys(plan, seeds=(20261110, 20261117))
    assert len(keys) == 8
    assert len({item.key for item in keys}) == 8
    assert keys == tuple(
        sorted(keys, key=lambda item: (item.compound_id, item.chain_id, item.seed))
    )
    assert all(isinstance(item, ChainExecutionKey) for item in keys)
    records = context_chain_record_keys(plan)
    assert len(records) == 4
    assert all(isinstance(item, ContextChainRecordKey) for item in records)
    assert len({item.key for item in records}) == 4


def test_chain_plan_requires_structure_chain_identifiers() -> None:
    with pytest.raises(ValueError, match="structure_chain"):
        plan_chain_structural_execution(
            plan_id="chain_plan",
            eligibility=_eligibility(),
            context=_context(),
            compound_ids=("CMPD_000007",),
            receptor_pool=(ExternalIdentifier(namespace="pdb_entry", value="1B38"),),
            origin_of_chain={
                "1B38": ExternalIdentifier(namespace="pdb_entry", value="1B38")
            },
        )


def test_chain_execution_keys_reject_duplicate_seeds() -> None:
    plan = plan_chain_structural_execution(
        plan_id="chain_plan",
        eligibility=_eligibility(),
        context=_context(),
        compound_ids=("CMPD_000007",),
        receptor_pool=_chain_pool(),
        origin_of_chain={
            "1B38A": ExternalIdentifier(namespace="pdb_entry", value="1B38"),
            "2C5OA": ExternalIdentifier(namespace="pdb_entry", value="2C5O"),
        },
    )
    with pytest.raises(ValueError, match="duplicates"):
        chain_execution_keys(plan, seeds=(20261110, 20261110))


def test_plan_rejects_duplicate_compound_chain_pair() -> None:
    plan = plan_chain_structural_execution(
        plan_id="chain_plan",
        eligibility=_eligibility(),
        context=_context(),
        compound_ids=("CMPD_000007",),
        receptor_pool=_chain_pool(),
        origin_of_chain={
            "1B38A": ExternalIdentifier(namespace="pdb_entry", value="1B38"),
            "2C5OA": ExternalIdentifier(namespace="pdb_entry", value="2C5O"),
        },
    )
    duplicate = plan.requests[0]
    duplicate_two = type(duplicate)(
        request_id="request_000002",
        compound=duplicate.compound,
        clearance=duplicate.clearance,
        chain_id=duplicate.chain_id,
    )
    with pytest.raises(StructureLeakageError, match="repeats a compound/receptor"):
        type(plan)(
            plan_id="duplicate_plan",
            context=plan.context,
            policy_id=plan.policy_id,
            eligible_receptors=plan.eligible_receptors,
            requests=(duplicate, duplicate_two),
            granted_decision=plan.granted_decision,
        )


def test_chain_execution_key_rejects_boolean_seed() -> None:
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        ChainExecutionKey(compound_id="CMPD_000001", chain_id="1B38A", seed=True)
