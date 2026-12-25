"""Structural leakage control for receptor-dependent evaluation.

A receptor structure derived from a ligand, or from a ligand's grouping
component, carries that ligand's experimental complex geometry. Using such a
receptor to predict a held-out ligand therefore leaks test information into the
prediction. This module makes that exclusion explicit, engine independent and
mandatory at the structural execution-planning boundary.

Convention: a *context* is one evaluation context. Its first segment is the
outer assessment fold and its optional second segment is the inner selection
fold. The context's held-out compounds are the compounds the prediction is
scored against inside that context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import combinations
from typing import TYPE_CHECKING

from pyedel.data.targets import ExternalIdentifier
from pyedel.receptors._validation import is_of_type

if TYPE_CHECKING:
    from pyedel.evaluation.assignments import FoldAssignment


__all__ = [
    "CocrystalLigandLinkage",
    "EvaluationContext",
    "ReceptorDerivative",
    "ReceptorEligibilityDecision",
    "ReceptorEligibilityPolicy",
    "ReceptorEligibilitySet",
    "ReceptorOrigin",
    "StructureLeakageError",
    "build_context_eligibility",
]


_CONTEXT_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_ORIGIN_NAMESPACES = frozenset({"pdb_entry", "structure_chain"})


class StructureLeakageError(ValueError):
    """Raised when receptor provenance is unsafe or cannot be verified."""

    def __init__(
        self,
        *,
        reason: str,
        context_id: str | None = None,
        evidence: tuple[str, ...] = (),
    ) -> None:
        """Build a failure message that names the context and its evidence."""
        prefix = f"{context_id}: " if context_id else ""
        detail = "; ".join(evidence) if evidence else "no additional evidence"
        self.reason = reason
        self.context_id = context_id
        self.evidence = evidence
        super().__init__(f"{prefix}{reason} [{detail}]")


def _clean_text(field_name: str, value: str) -> str:
    """Validate one required whitespace-free identifier."""
    if not is_of_type(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if not value or value != value.strip():
        raise ValueError(
            f"{field_name} must be non-empty without surrounding whitespace."
        )
    return value


def _key(identifier: ExternalIdentifier) -> tuple[str, str]:
    """Return the case-insensitive comparison key of one identifier."""
    return (identifier.namespace.casefold(), identifier.value.casefold())


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationContext:
    """One evaluation context identified by its outer and optional inner fold."""

    outer_fold_id: str
    inner_fold_id: str | None = None

    def __post_init__(self) -> None:
        """Validate context identifiers against the evaluation identifier form."""
        for field_name, value in (
            ("outer_fold_id", self.outer_fold_id),
            ("inner_fold_id", self.inner_fold_id),
        ):
            if value is None:
                continue
            if (
                not is_of_type(value, str)
                or _CONTEXT_ID_PATTERN.fullmatch(value) is None
            ):
                raise ValueError(
                    f"{field_name} must use lowercase letters, digits, and "
                    "underscores and must start with a letter."
                )

    @property
    def context_id(self) -> str:
        """Return the stable combined context identifier."""
        if self.inner_fold_id is None:
            return self.outer_fold_id
        return f"{self.outer_fold_id}::{self.inner_fold_id}"


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorOrigin:
    """Source structure that a receptor is derived from."""

    structure_identifier: ExternalIdentifier
    chain_identifiers: tuple[ExternalIdentifier, ...]
    aliases: tuple[ExternalIdentifier, ...] = ()

    def __post_init__(self) -> None:
        """Validate structure identity, chain context, and alias hygiene."""
        if not is_of_type(self.structure_identifier, ExternalIdentifier):
            raise ValueError("structure_identifier must be an ExternalIdentifier.")
        _clean_text(
            "structure_identifier.namespace", self.structure_identifier.namespace
        )

        if not is_of_type(self.chain_identifiers, tuple) or not self.chain_identifiers:
            raise ValueError("chain_identifiers must be a non-empty tuple.")
        for identifier in self.chain_identifiers:
            if not is_of_type(identifier, ExternalIdentifier):
                raise ValueError(
                    "Every chain_identifiers item must be an ExternalIdentifier."
                )
        chain_keys = tuple(map(_key, self.chain_identifiers))
        if len(set(chain_keys)) != len(chain_keys):
            raise ValueError("chain_identifiers must not contain duplicates.")
        if _key(self.structure_identifier) in set(chain_keys):
            raise ValueError(
                "structure_identifier must not collide with a chain identifier."
            )

        if not is_of_type(self.aliases, tuple):
            raise ValueError("aliases must be a tuple.")
        for identifier in self.aliases:
            if not is_of_type(identifier, ExternalIdentifier):
                raise ValueError("Every aliases item must be an ExternalIdentifier.")
        alias_keys = tuple(map(_key, self.aliases))
        if len(set(alias_keys)) != len(alias_keys):
            raise ValueError("aliases must not contain duplicates.")
        if set(alias_keys) & (set(chain_keys) | {_key(self.structure_identifier)}):
            raise ValueError(
                "aliases must not repeat the structure or chain identifiers."
            )

    @property
    def all_identifiers(self) -> tuple[ExternalIdentifier, ...]:
        """Return every identifier that resolves to this origin."""
        return (
            self.structure_identifier,
            *self.chain_identifiers,
            *self.aliases,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorDerivative:
    """One prepared or engine-specific artifact derived from a receptor origin."""

    derivative_identifier: ExternalIdentifier
    origin: ReceptorOrigin
    aliases: tuple[ExternalIdentifier, ...] = ()

    def __post_init__(self) -> None:
        """Validate derivative identity and alias hygiene."""
        if not is_of_type(self.derivative_identifier, ExternalIdentifier):
            raise ValueError("derivative_identifier must be an ExternalIdentifier.")
        if not is_of_type(self.origin, ReceptorOrigin):
            raise ValueError("origin must be a ReceptorOrigin.")
        if not is_of_type(self.aliases, tuple):
            raise ValueError("aliases must be a tuple.")
        for identifier in self.aliases:
            if not is_of_type(identifier, ExternalIdentifier):
                raise ValueError("Every aliases item must be an ExternalIdentifier.")
        alias_keys = tuple(map(_key, self.aliases))
        if len(set(alias_keys)) != len(alias_keys):
            raise ValueError("aliases must not contain duplicates.")

    @property
    def all_identifiers(self) -> tuple[ExternalIdentifier, ...]:
        """Return every identifier that resolves to this derivative."""
        return (self.derivative_identifier, *self.aliases)


@dataclass(frozen=True, slots=True, kw_only=True)
class CocrystalLigandLinkage:
    """Verified linkage between one receptor origin and one bound ligand identity.

    Provenance is kept separate for the structure, the chain, the chemical
    component, the admitted ligand and the grouping component. Nothing is
    inferred from a filename or an engine-specific identifier.
    """

    origin: ReceptorOrigin
    component_identifier: ExternalIdentifier
    component_role: str
    ligand_identifier: ExternalIdentifier
    grouping_component_id: str | None = None

    def __post_init__(self) -> None:
        """Validate linkage provenance and the ligand/component relationship."""
        if not is_of_type(self.origin, ReceptorOrigin):
            raise ValueError("origin must be a ReceptorOrigin.")
        if not is_of_type(self.component_identifier, ExternalIdentifier):
            raise ValueError("component_identifier must be an ExternalIdentifier.")
        _clean_text("component_role", self.component_role)
        if not is_of_type(self.ligand_identifier, ExternalIdentifier):
            raise ValueError("ligand_identifier must be an ExternalIdentifier.")
        if self.grouping_component_id is not None:
            _clean_text("grouping_component_id", self.grouping_component_id)

    def matched_grouping_components(
        self,
        component_members: dict[str, tuple[str, ...]],
    ) -> frozenset[str]:
        """Return every grouping component that contains the linked ligand."""
        matches = {
            component_id
            for component_id, members in component_members.items()
            if self.ligand_identifier.value in members
        }
        if self.grouping_component_id is not None:
            declared = component_members.get(self.grouping_component_id)
            if declared is None:
                raise StructureLeakageError(
                    reason=(
                        "declared grouping component "
                        f"{self.grouping_component_id} is absent from the "
                        "grouping evidence"
                    ),
                )
            if self.ligand_identifier.value not in declared:
                raise StructureLeakageError(
                    reason=(
                        "declared grouping component "
                        f"{self.grouping_component_id} does not contain the "
                        f"linked ligand {self.ligand_identifier.value}"
                    ),
                )
            if matches and matches != {self.grouping_component_id}:
                raise StructureLeakageError(
                    reason=(
                        "contradictory grouping provenance for ligand "
                        f"{self.ligand_identifier.value}"
                    ),
                    evidence=tuple(sorted(matches | {self.grouping_component_id})),
                )
            return frozenset({self.grouping_component_id})
        if len(matches) != 1:
            raise StructureLeakageError(
                reason=(
                    "ligand "
                    f"{self.ligand_identifier.value} does not resolve to exactly "
                    "one grouping component"
                ),
                evidence=tuple(sorted(matches)),
            )
        return frozenset(matches)


class ReceptorEligibilityPolicy:
    """Declared scientific rule that maps held-out components to exclusions."""

    def __init__(self, *, policy_id: str) -> None:
        """Name one policy revision so decisions stay attributable."""
        _clean_text("policy_id", policy_id)
        self._policy_id = policy_id

    @property
    def policy_id(self) -> str:
        """Return the policy identifier."""
        return self._policy_id

    def exclusion_pairs(
        self,
        *,
        linkages: tuple[CocrystalLigandLinkage, ...],
        component_members: dict[str, tuple[str, ...]],
    ) -> dict[tuple[str, str], tuple[CocrystalLigandLinkage, ...]]:
        """Return (component, origin) pairs whose use would leak structure."""
        pairs: dict[tuple[str, str], list[CocrystalLigandLinkage]] = {}
        for linkage in linkages:
            for component_id in linkage.matched_grouping_components(component_members):
                pairs.setdefault(
                    (component_id, _origin_key(linkage.origin)), []
                ).append(linkage)
        return {
            key: tuple(sorted(items, key=lambda item: item.component_identifier.value))
            for key, items in sorted(pairs.items())
        }


def _origin_key(origin: ReceptorOrigin) -> str:
    """Return a stable comparison key for one receptor origin."""
    return (
        f"{origin.structure_identifier.namespace}:{origin.structure_identifier.value}"
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorEligibilityDecision:
    """Provenance-bearing eligibility decision for one evaluation context."""

    policy_id: str
    context: EvaluationContext
    held_out_components: tuple[str, ...]
    excluded_origin_keys: tuple[str, ...]
    excluded_derivative_keys: tuple[str, ...]
    eligible_origin_keys: tuple[str, ...]
    excluded_origin_identifiers: tuple[str, ...] = ()
    excluded_derivative_identifiers: tuple[str, ...] = ()

    @property
    def excluded_identifiers(self) -> frozenset[str]:
        """Return every excluded identifier, including origin and chain aliases."""
        return frozenset(
            (*self.excluded_origin_keys, *self.excluded_origin_identifiers)
        )

    @property
    def excluded_derivative_identifiers_all(self) -> frozenset[str]:
        """Return every excluded derivative identifier, including its aliases."""
        return frozenset(
            (
                *self.excluded_derivative_keys,
                *self.excluded_derivative_identifiers,
            )
        )

    def record(self) -> dict[str, object]:
        """Return a serialization-ready decision record."""
        return {
            "policy_id": self.policy_id,
            "context_id": self.context.context_id,
            "held_out_components": list(self.held_out_components),
            "excluded_origin_keys": list(self.excluded_origin_keys),
            "excluded_derivative_keys": list(self.excluded_derivative_keys),
            "eligible_origin_keys": list(self.eligible_origin_keys),
            "eligible_origin_count": len(self.eligible_origin_keys),
            "excluded_origin_count": len(self.excluded_origin_keys),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorEligibilitySet:
    """Complete eligibility decisions for one grouped evaluation plan."""

    policy_id: str
    decisions: tuple[ReceptorEligibilityDecision, ...]

    def __post_init__(self) -> None:
        """Validate policy identity and one decision per context."""
        _clean_text("policy_id", self.policy_id)
        if not is_of_type(self.decisions, tuple) or not self.decisions:
            raise ValueError("decisions must be a non-empty tuple.")
        if not all(
            map(
                lambda item: is_of_type(item, ReceptorEligibilityDecision),
                self.decisions,
            )
        ):
            raise ValueError(
                "Every decisions item must be a ReceptorEligibilityDecision."
            )
        identifiers = tuple(map(lambda item: item.context.context_id, self.decisions))
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("decisions must not repeat an evaluation context.")
        if any(item.policy_id != self.policy_id for item in self.decisions):
            raise ValueError("every decision must cite the set policy identifier.")

    def for_context(self, context: EvaluationContext) -> ReceptorEligibilityDecision:
        """Return the decision of one evaluation context."""
        if not is_of_type(context, EvaluationContext):
            raise ValueError("context must be an EvaluationContext.")
        for decision in self.decisions:
            if decision.context == context:
                return decision
        raise StructureLeakageError(
            reason="no eligibility decision exists for this context",
            context_id=context.context_id,
        )

    def records(self) -> tuple[dict[str, object], ...]:
        """Return every decision as a serialization-ready record."""
        return tuple(item.record() for item in self.decisions)


def _outer_held_out_compounds(
    *,
    outer_fold_id: str,
    assignment: FoldAssignment,
) -> set[str]:
    """Return the compounds the enclosing outer assessment holds out."""
    return {
        item.compound_id
        for item in assignment.assignments
        if item.outer_fold_id == outer_fold_id
    }


def _context_component_scope(
    *,
    context: EvaluationContext,
    assignment: FoldAssignment,
    component_of: dict[str, str],
) -> tuple[str, ...]:
    """Return the grouping components a context must treat as held out.

    An inner selection context inherits every exclusion imposed by its
    enclosing outer-test context, because the outer-test compounds are still
    unseen during nested model selection. The effective scope is therefore the
    union of the outer-test components and the current inner-validation
    components.
    """
    compound_ids = _outer_held_out_compounds(
        outer_fold_id=context.outer_fold_id, assignment=assignment
    )
    if context.inner_fold_id is not None:
        for item in assignment.assignments:
            for inner_context, inner_fold in item.inner_fold_ids:
                if (
                    inner_context == context.outer_fold_id
                    and inner_fold == context.inner_fold_id
                ):
                    compound_ids.add(item.compound_id)
    if not compound_ids:
        raise StructureLeakageError(
            reason="context holds out no compound, so eligibility is undefined",
            context_id=context.context_id,
        )
    return tuple(sorted({component_of[compound_id] for compound_id in compound_ids}))


def build_context_eligibility(
    *,
    policy: ReceptorEligibilityPolicy,
    assignment: FoldAssignment,
    linkages: tuple[CocrystalLigandLinkage, ...],
    component_members: dict[str, tuple[str, ...]],
    origins: tuple[ReceptorOrigin, ...],
    derivatives: tuple[ReceptorDerivative, ...] = (),
) -> ReceptorEligibilitySet:
    """Decide receptor eligibility for every outer and inner context."""
    if not is_of_type(policy, ReceptorEligibilityPolicy):
        raise StructureLeakageError(reason="policy must be a ReceptorEligibilityPolicy")
    from pyedel.evaluation.assignments import FoldAssignment

    if not is_of_type(assignment, FoldAssignment):
        raise StructureLeakageError(reason="assignment must be a FoldAssignment")
    if not is_of_type(linkages, tuple) or not linkages:
        raise StructureLeakageError(reason="linkages must be a non-empty tuple")
    if not all(map(lambda item: is_of_type(item, CocrystalLigandLinkage), linkages)):
        raise StructureLeakageError(reason="every linkage must be a linkage contract")
    if not is_of_type(origins, tuple) or not origins:
        raise StructureLeakageError(reason="origins must be a non-empty tuple")
    if not all(map(lambda item: is_of_type(item, ReceptorOrigin), origins)):
        raise StructureLeakageError(reason="every origin must be a ReceptorOrigin")
    if not is_of_type(derivatives, tuple):
        raise StructureLeakageError(reason="derivatives must be a tuple")
    if not all(map(lambda item: is_of_type(item, ReceptorDerivative), derivatives)):
        raise StructureLeakageError(
            reason="every derivative must be a ReceptorDerivative"
        )

    seen_identifiers: dict[tuple[str, str], str] = {}
    for origin in origins:
        for identifier in origin.all_identifiers:
            key = _key(identifier)
            if key in seen_identifiers:
                raise StructureLeakageError(
                    reason=("an identifier resolves to more than one receptor origin"),
                    evidence=(
                        f"{identifier.namespace}:{identifier.value}={seen_identifiers[key]}",
                    ),
                )
            seen_identifiers[key] = _origin_key(origin)
    origin_keys = {_origin_key(origin) for origin in origins}
    for derivative in derivatives:
        if _origin_key(derivative.origin) not in origin_keys:
            raise StructureLeakageError(
                reason=(
                    "a derivative cites an origin that is absent from the "
                    "receptor inventory"
                ),
                evidence=(
                    f"{derivative.derivative_identifier.namespace}:"
                    f"{derivative.derivative_identifier.value}",
                ),
            )
        for identifier in derivative.all_identifiers:
            key = _key(identifier)
            if key in seen_identifiers:
                raise StructureLeakageError(
                    reason=(
                        "an identifier resolves to more than one receptor artifact"
                    ),
                    evidence=(f"{identifier.namespace}:{identifier.value}",),
                )
            seen_identifiers[key] = _origin_key(derivative.origin)

    component_of = {
        item.compound_id: item.component_id for item in assignment.assignments
    }
    pairs = policy.exclusion_pairs(
        linkages=linkages, component_members=component_members
    )
    excluded_by_component: dict[str, set[str]] = {}
    for (component_id, origin_key), _group in pairs.items():
        excluded_by_component.setdefault(component_id, set()).add(origin_key)

    derivative_keys_by_origin: dict[str, set[str]] = {}
    for derivative in derivatives:
        derivative_keys_by_origin.setdefault(_origin_key(derivative.origin), set()).add(
            f"{derivative.derivative_identifier.namespace}:"
            f"{derivative.derivative_identifier.value}"
        )

    contexts: list[EvaluationContext] = []
    outer_folds = tuple(sorted({item.outer_fold_id for item in assignment.assignments}))
    inner_folds = tuple(
        sorted(
            {
                inner
                for item in assignment.assignments
                for _context, inner in item.inner_fold_ids
            }
        )
    )
    for outer_fold in outer_folds:
        contexts.append(EvaluationContext(outer_fold_id=outer_fold))
    for outer_fold in outer_folds:
        for inner_fold in inner_folds:
            contexts.append(
                EvaluationContext(outer_fold_id=outer_fold, inner_fold_id=inner_fold)
            )

    decisions: list[ReceptorEligibilityDecision] = []
    for context in contexts:
        held_out = _context_component_scope(
            context=context, assignment=assignment, component_of=component_of
        )
        excluded: set[str] = set()
        for component_id in held_out:
            excluded |= excluded_by_component.get(component_id, set())
        excluded_derivatives: set[str] = set()
        for origin_key in excluded:
            excluded_derivatives |= derivative_keys_by_origin.get(origin_key, set())
        origin_aliases: set[str] = set()
        derivative_aliases: set[str] = set()
        for origin in origins:
            if _origin_key(origin) in excluded:
                origin_aliases |= {
                    f"{item.namespace}:{item.value}" for item in origin.all_identifiers
                }
        for derivative in derivatives:
            if _origin_key(derivative.origin) in excluded:
                derivative_aliases |= {
                    f"{item.namespace}:{item.value}"
                    for item in derivative.all_identifiers
                }
        decisions.append(
            ReceptorEligibilityDecision(
                policy_id=policy.policy_id,
                context=context,
                held_out_components=held_out,
                excluded_origin_keys=tuple(sorted(excluded)),
                excluded_derivative_keys=tuple(sorted(excluded_derivatives)),
                eligible_origin_keys=tuple(
                    sorted(key for key in origin_keys if key not in excluded)
                ),
                excluded_origin_identifiers=tuple(sorted(origin_aliases)),
                excluded_derivative_identifiers=tuple(sorted(derivative_aliases)),
            )
        )

    eligibility = ReceptorEligibilitySet(
        policy_id=policy.policy_id, decisions=tuple(decisions)
    )
    _verify_context_unanimity(eligibility)
    _verify_linkage_coverage(pairs=pairs, origins=origins)
    return eligibility


def _verify_context_unanimity(eligibility: ReceptorEligibilitySet) -> None:
    """Require one exclusion set for every prediction inside a context."""
    for decision in eligibility.decisions:
        if set(decision.excluded_origin_keys) & set(decision.eligible_origin_keys):
            raise StructureLeakageError(
                reason="a receptor origin is both eligible and excluded",
                context_id=decision.context.context_id,
            )


def _verify_linkage_coverage(
    *,
    pairs: dict[tuple[str, str], tuple[CocrystalLigandLinkage, ...]],
    origins: tuple[ReceptorOrigin, ...],
) -> None:
    """Require every linkage to cite an origin held in the receptor inventory."""
    available = {_origin_key(origin) for origin in origins}
    for (_component_id, origin_key), group in pairs.items():
        if origin_key not in available:
            raise StructureLeakageError(
                reason="a linkage cites a receptor origin absent from the inventory",
                evidence=tuple(
                    f"{linkage.component_identifier.namespace}:"
                    f"{linkage.component_identifier.value}"
                    for linkage in group
                ),
            )


def verify_origin_separation(origins: tuple[ReceptorOrigin, ...]) -> None:
    """Require pairwise disjoint identifier sets across receptor origins."""
    for left, right in combinations(origins, 2):
        overlap = {_key(item) for item in left.all_identifiers} & {
            _key(item) for item in right.all_identifiers
        }
        if overlap:
            raise StructureLeakageError(
                reason="receptor origins share an identifier and are ambiguous",
                evidence=tuple(sorted(f"{ns}:{value}" for ns, value in overlap)),
            )
