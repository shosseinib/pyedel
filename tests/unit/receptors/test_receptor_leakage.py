"""Focused tests for structural leakage control and execution planning."""

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.targets import ExternalIdentifier
from pyedel.evaluation.assignments import FoldAssignment, MemberAssignment
from pyedel.receptors.execution import (
    ReceptorClearance,
    StructuralExecutionPlan,
    StructuralExecutionRequest,
    grant_clearance,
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
    verify_origin_separation,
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


def _derivative(origin: ReceptorOrigin, suffix: str) -> ReceptorDerivative:
    entry = origin.structure_identifier.value
    return ReceptorDerivative(
        derivative_identifier=ExternalIdentifier(
            namespace="prepared_receptor", value=f"{entry}{suffix}"
        ),
        origin=origin,
        aliases=(
            ExternalIdentifier(
                namespace="engine_receptor", value=f"{entry.lower()}{suffix.lower()}"
            ),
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


def _eligibility(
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


def test_exclusion_applies_to_every_context_holding_out_the_component() -> None:
    """Outer fold_01 and every inner context beneath it drop the receptor."""
    origins = (_origin("1W0X"), _origin("1B38"), _origin("2C5O"))
    eligibility = _eligibility(origins)

    excluded_contexts = {
        decision.context.context_id
        for decision in eligibility.decisions
        if "pdb_entry:1W0X" in decision.excluded_origin_keys
    }

    assert excluded_contexts == {
        "fold_01",
        "fold_01::fold_01",
        "fold_01::fold_02",
        "fold_02::fold_01",
        "fold_02::fold_02",
        "fold_03::fold_01",
        "fold_03::fold_02",
    }


def test_inner_context_inherits_outer_test_components() -> None:
    """An inner context cannot relax an exclusion set by its outer context."""
    origins = (_origin("1W0X"), _origin("1B38"), _origin("2C5O"))
    eligibility = _eligibility(origins)

    outer = eligibility.for_context(EvaluationContext(outer_fold_id="fold_01"))
    for inner in INNER:
        decision = eligibility.for_context(
            EvaluationContext(outer_fold_id="fold_01", inner_fold_id=inner)
        )
        assert set(outer.held_out_components) <= set(decision.held_out_components)
        assert set(outer.excluded_origin_keys) <= set(decision.excluded_origin_keys)
        assert set(decision.eligible_origin_keys) <= set(outer.eligible_origin_keys)


def test_inherited_exclusion_removes_derivatives_from_inner_plans() -> None:
    """A derivative excluded by the outer context is also excluded inside it."""
    base = _origin("1W0X")
    origins = (base, _origin("1B38"))
    derivative = _derivative(base, "_prepared")
    eligibility = _eligibility(origins, derivatives=(derivative,))

    plan = plan_structural_execution(
        plan_id="inner_context_plan",
        eligibility=eligibility,
        context=EvaluationContext(outer_fold_id="fold_01", inner_fold_id="fold_02"),
        compound_ids=("CMPD_000010",),
        receptor_pool=(
            ExternalIdentifier(namespace="pdb_entry", value="1W0X"),
            ExternalIdentifier(namespace="pdb_entry", value="1B38"),
            ExternalIdentifier(namespace="prepared_receptor", value="1W0X_prepared"),
            ExternalIdentifier(namespace="engine_receptor", value="1w0x_prepared"),
        ),
        receptor_of={
            "CMPD_000010": ExternalIdentifier(namespace="pdb_entry", value="1B38")
        },
    )

    assert [item.value for item in plan.eligible_receptors] == ["1B38"]


def test_inherited_exclusion_also_applies_to_aliases() -> None:
    """An alias of the excluded origin is refused inside an inherited context."""
    origins = (_origin("1W0X"), _origin("1B38"))
    eligibility = _eligibility(origins)
    decision = eligibility.for_context(
        EvaluationContext(outer_fold_id="fold_01", inner_fold_id="fold_01")
    )

    with pytest.raises(StructureLeakageError, match="excluded from this context"):
        ReceptorClearance(
            decision=decision,
            receptor=ExternalIdentifier(namespace="legacy_label", value="1w0xa"),
        )


def test_outer_folds_with_component_in_training_keep_the_receptor() -> None:
    """When group_a is training evidence, its receptor stays eligible."""
    origins = (_origin("1W0X"), _origin("1B38"), _origin("2C5O"))
    eligibility = _eligibility(origins)

    for fold in ("fold_02", "fold_03"):
        decision = eligibility.for_context(EvaluationContext(outer_fold_id=fold))
        assert "pdb_entry:1W0X" not in decision.excluded_origin_keys
        assert "pdb_entry:1W0X" in decision.eligible_origin_keys


def test_unrelated_receptors_are_retained() -> None:
    """A receptor without a linkage stays eligible in every context."""
    origins = (_origin("1W0X"), _origin("1B38"), _origin("2C5O"))
    eligibility = _eligibility(origins)

    decision = eligibility.for_context(EvaluationContext(outer_fold_id="fold_01"))
    assert set(decision.eligible_origin_keys) == {
        "pdb_entry:1B38",
        "pdb_entry:2C5O",
    }
    assert decision.excluded_origin_keys == ("pdb_entry:1W0X",)
    assert decision.eligible_origin_keys == tuple(sorted(decision.eligible_origin_keys))


def test_derivatives_inherit_the_exclusion() -> None:
    """A prepared or engine-specific derivative of an excluded origin is excluded."""
    base = _origin("1W0X")
    origins = (base, _origin("1B38"))
    derivative = _derivative(base, "_prepared")
    eligibility = _eligibility(origins, derivatives=(derivative,))

    decision = eligibility.for_context(EvaluationContext(outer_fold_id="fold_01"))

    assert decision.excluded_derivative_keys == ("prepared_receptor:1W0X_prepared",)
    plan = plan_structural_execution(
        plan_id="context_plan",
        eligibility=eligibility,
        context=EvaluationContext(outer_fold_id="fold_01"),
        compound_ids=("CMPD_000136",),
        receptor_pool=(
            ExternalIdentifier(namespace="prepared_receptor", value="1W0X_prepared"),
            ExternalIdentifier(namespace="pdb_entry", value="1B38"),
        ),
        receptor_of={
            "CMPD_000136": ExternalIdentifier(namespace="pdb_entry", value="1B38")
        },
    )
    assert [item.value for item in plan.eligible_receptors] == ["1B38"]


def test_derivative_alias_cannot_bypass_exclusion() -> None:
    """An engine alias of an excluded derivative must be refused."""
    base = _origin("1W0X")
    origins = (base, _origin("1B38"))
    derivative = _derivative(base, "_prepared")
    eligibility = _eligibility(origins, derivatives=(derivative,))
    decision = eligibility.for_context(EvaluationContext(outer_fold_id="fold_01"))

    with pytest.raises(StructureLeakageError, match="excluded from this context"):
        ReceptorClearance(
            decision=decision,
            receptor=ExternalIdentifier(
                namespace="engine_receptor", value="1w0x_prepared"
            ),
        )


def test_origin_alias_resolves_to_the_excluded_origin() -> None:
    """A legacy alias of an excluded origin must be refused as well."""
    origins = (_origin("1W0X"), _origin("1B38"))
    eligibility = _eligibility(origins)
    decision = eligibility.for_context(EvaluationContext(outer_fold_id="fold_01"))

    with pytest.raises(StructureLeakageError, match="excluded from this context"):
        ReceptorClearance(
            decision=decision,
            receptor=ExternalIdentifier(namespace="legacy_label", value="1w0xa"),
        )


def test_shared_identifier_between_origins_fails_closed() -> None:
    """Ambiguous alias resolution must stop the build."""
    left = ReceptorOrigin(
        structure_identifier=ExternalIdentifier(namespace="pdb_entry", value="1W0X"),
        chain_identifiers=(
            ExternalIdentifier(namespace="structure_chain", value="1W0XA"),
        ),
        aliases=(ExternalIdentifier(namespace="legacy_label", value="shared"),),
    )
    right = ReceptorOrigin(
        structure_identifier=ExternalIdentifier(namespace="pdb_entry", value="1B38"),
        chain_identifiers=(
            ExternalIdentifier(namespace="structure_chain", value="1B38A"),
        ),
        aliases=(ExternalIdentifier(namespace="legacy_label", value="shared"),),
    )

    with pytest.raises(StructureLeakageError, match="more than one receptor origin"):
        _eligibility((left, right))


def test_ambiguous_ligand_component_mapping_fails_closed() -> None:
    """A ligand present in two grouping components cannot be resolved silently."""
    origins = (_origin("1W0X"), _origin("1B38"))
    members = {"group_a": ("L136",), "group_b": ("L136",)}

    with pytest.raises(StructureLeakageError, match="exactly"):
        build_context_eligibility(
            policy=ReceptorEligibilityPolicy(policy_id="t8_context_wide_v1"),
            assignment=_assignment(),
            linkages=(_linkage(origins[0], "L136"),),
            component_members=members,
            origins=origins,
        )


def test_contradictory_declared_component_fails_closed() -> None:
    """A declared component that does not contain the ligand must raise."""
    origin = _origin("1W0X")
    linkage = CocrystalLigandLinkage(
        origin=origin,
        component_identifier=ExternalIdentifier(
            namespace="chemical_component", value="OLO"
        ),
        component_role="ligand",
        ligand_identifier=ExternalIdentifier(namespace="ligand", value="L136"),
        grouping_component_id="group_b",
    )

    with pytest.raises(StructureLeakageError, match="does not contain"):
        build_context_eligibility(
            policy=ReceptorEligibilityPolicy(policy_id="t8_context_wide_v1"),
            assignment=_assignment(),
            linkages=(linkage,),
            component_members=_members(),
            origins=(origin, _origin("1B38")),
        )


def test_linkage_citing_unknown_origin_fails_closed() -> None:
    """A linkage for a receptor outside the inventory must raise."""
    known = _origin("1W0X")
    unknown = _origin("9XYZ")

    with pytest.raises(StructureLeakageError, match="absent from the inventory"):
        build_context_eligibility(
            policy=ReceptorEligibilityPolicy(policy_id="t8_context_wide_v1"),
            assignment=_assignment(),
            linkages=(_linkage(unknown, "L136"),),
            component_members=_members(),
            origins=(known,),
        )


def test_derivative_citing_unknown_origin_fails_closed() -> None:
    """A derivative must resolve to an inventoried origin."""
    base = _origin("1W0X")
    with pytest.raises(
        StructureLeakageError, match="absent from the receptor inventory"
    ):
        build_context_eligibility(
            policy=ReceptorEligibilityPolicy(policy_id="t8_context_wide_v1"),
            assignment=_assignment(),
            linkages=(_linkage(base, "L136"),),
            component_members=_members(),
            origins=(_origin("1B38"),),
            derivatives=(_derivative(base, "_prepared"),),
        )


def test_planning_filters_the_pool_and_builds_requests() -> None:
    """The plan receives only eligible receptors and one request per compound."""
    origins = (_origin("1W0X"), _origin("1B38"), _origin("2C5O"))
    eligibility = _eligibility(origins)

    plan = plan_structural_execution(
        plan_id="context_plan",
        eligibility=eligibility,
        context=EvaluationContext(outer_fold_id="fold_01"),
        compound_ids=("CMPD_000136", "CMPD_000202"),
        receptor_pool=tuple(
            ExternalIdentifier(namespace="pdb_entry", value=value)
            for value in ("1W0X", "1B38", "2C5O")
        ),
        receptor_of={
            "CMPD_000136": ExternalIdentifier(namespace="pdb_entry", value="1B38"),
            "CMPD_000202": ExternalIdentifier(namespace="pdb_entry", value="2C5O"),
        },
    )

    assert [item.value for item in plan.eligible_receptors] == ["1B38", "2C5O"]
    assert len(plan.requests) == 2
    assert all(request.clearance.receptor.value != "1W0X" for request in plan.requests)
    assert (
        plan.fingerprint()
        == plan_structural_execution(
            plan_id="context_plan",
            eligibility=eligibility,
            context=EvaluationContext(outer_fold_id="fold_01"),
            compound_ids=("CMPD_000136", "CMPD_000202"),
            receptor_pool=tuple(
                ExternalIdentifier(namespace="pdb_entry", value=value)
                for value in ("2C5O", "1B38", "1W0X")
            ),
            receptor_of={
                "CMPD_000136": ExternalIdentifier(namespace="pdb_entry", value="1B38"),
                "CMPD_000202": ExternalIdentifier(namespace="pdb_entry", value="2C5O"),
            },
        ).fingerprint()
    )


def test_plan_rejects_a_pool_of_only_excluded_receptors() -> None:
    """An empty eligible pool must stop planning instead of silently proceeding."""
    origins = (_origin("1W0X"),)
    eligibility = _eligibility(origins)

    with pytest.raises(StructureLeakageError, match="no receptor remains eligible"):
        plan_structural_execution(
            plan_id="context_plan",
            eligibility=eligibility,
            context=EvaluationContext(outer_fold_id="fold_01"),
            compound_ids=("CMPD_000136",),
            receptor_pool=(ExternalIdentifier(namespace="pdb_entry", value="1W0X"),),
            receptor_of={
                "CMPD_000136": ExternalIdentifier(namespace="pdb_entry", value="1W0X")
            },
        )


def test_request_cannot_be_built_without_a_clearance() -> None:
    """A structural request requires a granted clearance object."""
    with pytest.raises(ValueError, match="clearance must be a ReceptorClearance"):
        StructuralExecutionRequest(
            request_id="request_000001",
            compound=CompoundIdentity(compound_id="CMPD_000136", preferred_name="L136"),
            clearance="pdb_entry:1W0X",  # type: ignore[arg-type]
        )


def test_plan_rejects_a_receptor_outside_the_granted_pool() -> None:
    """A tampered eligible pool cannot be constructed."""
    origins = (_origin("1W0X"), _origin("1B38"))
    eligibility = _eligibility(origins)
    decision = eligibility.for_context(EvaluationContext(outer_fold_id="fold_01"))
    clearance = grant_clearance(
        eligibility=eligibility,
        context=EvaluationContext(outer_fold_id="fold_01"),
        receptor=ExternalIdentifier(namespace="pdb_entry", value="1B38"),
    )

    with pytest.raises(StructureLeakageError, match="policy did not grant"):
        StructuralExecutionPlan(
            plan_id="context_plan",
            context=EvaluationContext(outer_fold_id="fold_01"),
            policy_id=eligibility.policy_id,
            eligible_receptors=(
                ExternalIdentifier(namespace="pdb_entry", value="1B38"),
                ExternalIdentifier(namespace="pdb_entry", value="2C5O"),
            ),
            requests=(
                StructuralExecutionRequest(
                    request_id="request_000001",
                    compound=CompoundIdentity(
                        compound_id="CMPD_000136", preferred_name="L136"
                    ),
                    clearance=clearance,
                ),
            ),
            granted_decision=decision,
        )


def test_plan_rejects_an_excluded_receptor_in_the_pool() -> None:
    """An excluded receptor inside the pool invalidates the plan."""
    origins = (_origin("1W0X"), _origin("1B38"))
    eligibility = _eligibility(origins)
    decision = eligibility.for_context(EvaluationContext(outer_fold_id="fold_01"))
    clearance = grant_clearance(
        eligibility=eligibility,
        context=EvaluationContext(outer_fold_id="fold_01"),
        receptor=ExternalIdentifier(namespace="pdb_entry", value="1B38"),
    )

    with pytest.raises(StructureLeakageError, match="contains an excluded receptor"):
        StructuralExecutionPlan(
            plan_id="context_plan",
            context=EvaluationContext(outer_fold_id="fold_01"),
            policy_id=eligibility.policy_id,
            eligible_receptors=(
                ExternalIdentifier(namespace="pdb_entry", value="1B38"),
                ExternalIdentifier(namespace="pdb_entry", value="1W0X"),
            ),
            requests=(
                StructuralExecutionRequest(
                    request_id="request_000001",
                    compound=CompoundIdentity(
                        compound_id="CMPD_000136", preferred_name="L136"
                    ),
                    clearance=clearance,
                ),
            ),
            granted_decision=decision,
        )


def test_clearance_for_a_different_context_is_refused_by_the_planner() -> None:
    """A clearance from another context must not authorize a request here."""
    origins = (_origin("1W0X"), _origin("1B38"))
    eligibility = _eligibility(origins)
    clear_decision = eligibility.for_context(EvaluationContext(outer_fold_id="fold_02"))
    clearance = ReceptorClearance(
        decision=clear_decision,
        receptor=ExternalIdentifier(namespace="pdb_entry", value="1W0X"),
    )

    with pytest.raises(StructureLeakageError, match="different context"):
        StructuralExecutionPlan(
            plan_id="context_plan",
            context=EvaluationContext(outer_fold_id="fold_01"),
            policy_id=eligibility.policy_id,
            eligible_receptors=(
                ExternalIdentifier(namespace="pdb_entry", value="1B38"),
            ),
            requests=(
                StructuralExecutionRequest(
                    request_id="request_000001",
                    compound=CompoundIdentity(
                        compound_id="CMPD_000136", preferred_name="L136"
                    ),
                    clearance=clearance,
                ),
            ),
            granted_decision=eligibility.for_context(
                EvaluationContext(outer_fold_id="fold_01")
            ),
        )


def test_missing_context_decision_fails_closed() -> None:
    """Planning an unknown context must raise rather than default to eligible."""
    origins = (_origin("1W0X"), _origin("1B38"))
    eligibility = _eligibility(origins)

    with pytest.raises(StructureLeakageError, match="no eligibility decision"):
        plan_structural_execution(
            plan_id="context_plan",
            eligibility=eligibility,
            context=EvaluationContext(outer_fold_id="fold_99"),
            compound_ids=("CMPD_000136",),
            receptor_pool=(ExternalIdentifier(namespace="pdb_entry", value="1B38"),),
            receptor_of={
                "CMPD_000136": ExternalIdentifier(namespace="pdb_entry", value="1B38")
            },
        )


def test_origin_separation_detects_overlap() -> None:
    """Two origins sharing an identifier are ambiguous."""
    left = _origin("1W0X")
    right = ReceptorOrigin(
        structure_identifier=ExternalIdentifier(namespace="pdb_entry", value="1B38"),
        chain_identifiers=(
            ExternalIdentifier(namespace="structure_chain", value="1B38A"),
        ),
        aliases=(ExternalIdentifier(namespace="pdb_entry", value="1W0X"),),
    )

    with pytest.raises(StructureLeakageError, match="ambiguous"):
        verify_origin_separation((left, right))


def test_eligibility_is_independent_of_engine_choice() -> None:
    """Decisions depend only on provenance, not on an engine identifier."""
    origins = (_origin("1W0X"), _origin("1B38"))
    first = _eligibility(origins)
    second = build_context_eligibility(
        policy=ReceptorEligibilityPolicy(policy_id="t8_context_wide_v1"),
        assignment=_assignment(),
        linkages=(_linkage(origins[0], "L136"),),
        component_members=_members(),
        origins=origins,
        derivatives=(),
    )

    assert first.records() == second.records()
