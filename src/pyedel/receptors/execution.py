"""Structural execution planning that cannot bypass receptor eligibility.

A structural request is only constructible from a *granted* eligibility
decision, so no request can exist without a policy-issued clearance. The plan
holds the eligible receptor pool for one evaluation context and rejects any
requested receptor outside that pool. Planning produces identifiers only; it
prepares nothing and executes nothing.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Mapping

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.targets import ExternalIdentifier
from pyedel.receptors._validation import is_of_type
from pyedel.receptors.leakage import (
    EvaluationContext,
    ReceptorEligibilityDecision,
    ReceptorEligibilitySet,
    StructureLeakageError,
)


__all__ = [
    "ReceptorClearance",
    "StructuralExecutionPlan",
    "StructuralExecutionPlanSet",
    "ChainExecutionKey",
    "ContextChainRecordKey",
    "grant_clearance",
    "StructuralExecutionRequest",
    "chain_execution_keys",
    "context_chain_record_keys",
    "plan_chain_structural_execution",
    "plan_structural_execution",
]


_PLAN_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*")


def _clean_id(field_name: str, value: str) -> str:
    """Validate one lowercase planning identifier."""
    if not is_of_type(value, str) or _PLAN_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must use lowercase letters, digits, and underscores "
            "and must start with a letter."
        )
    return value


def _identifier_key(identifier: ExternalIdentifier) -> str:
    """Return the comparison key used by the eligibility policy."""
    return f"{identifier.namespace}:{identifier.value}"


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorClearance:
    """Proof that one receptor may be used inside one evaluation context.

    A clearance can only be produced by a granted eligibility decision. It is
    the sole constructor input for a structural request, so the policy cannot be
    sidestepped by building a request directly.
    """

    decision: ReceptorEligibilityDecision
    receptor: ExternalIdentifier

    def __post_init__(self) -> None:
        """Require a granted decision that lists the receptor as eligible."""
        if not is_of_type(self.decision, ReceptorEligibilityDecision):
            raise ValueError("decision must be a ReceptorEligibilityDecision.")
        if not is_of_type(self.receptor, ExternalIdentifier):
            raise ValueError("receptor must be an ExternalIdentifier.")
        key = _identifier_key(self.receptor)
        if key in self.decision.excluded_identifiers or key in (
            self.decision.excluded_derivative_identifiers_all
        ):
            raise StructureLeakageError(
                reason=(
                    "receptor is excluded from this context by the structural "
                    "leakage policy"
                ),
                context_id=self.decision.context.context_id,
                evidence=(key,),
            )
        if key not in set(self.decision.eligible_origin_keys):
            raise StructureLeakageError(
                reason=(
                    "receptor is not part of the eligible pool granted for this context"
                ),
                context_id=self.decision.context.context_id,
                evidence=(key,),
            )

    @property
    def context(self) -> EvaluationContext:
        """Return the evaluation context this clearance belongs to."""
        return self.decision.context


@dataclass(frozen=True, slots=True, kw_only=True)
class StructuralExecutionRequest:
    """One planned receptor-dependent prediction for a held-out compound."""

    request_id: str
    compound: CompoundIdentity
    clearance: ReceptorClearance
    chain_id: str | None = None

    def __post_init__(self) -> None:
        """Validate request identity, compound identity, clearance and chain."""
        _clean_id("request_id", self.request_id)
        if not is_of_type(self.compound, CompoundIdentity):
            raise ValueError("compound must be a CompoundIdentity.")
        if not is_of_type(self.clearance, ReceptorClearance):
            raise ValueError("clearance must be a ReceptorClearance.")
        if self.chain_id is not None:
            if (
                not is_of_type(self.chain_id, str)
                or _CHAIN_ID_PATTERN.fullmatch(self.chain_id) is None
            ):
                raise ValueError("chain_id must be a chain identifier or None.")

    @property
    def context(self) -> EvaluationContext:
        """Return the evaluation context of this request."""
        return self.clearance.context


@dataclass(frozen=True, slots=True, kw_only=True)
class StructuralExecutionPlan:
    """Eligible receptor pool and planned requests for one evaluation context."""

    plan_id: str
    context: EvaluationContext
    policy_id: str
    eligible_receptors: tuple[ExternalIdentifier, ...]
    requests: tuple[StructuralExecutionRequest, ...]
    granted_decision: ReceptorEligibilityDecision

    def __post_init__(self) -> None:
        """Re-check eligibility so a tampered plan cannot remain constructible."""
        _clean_id("plan_id", self.plan_id)
        if not is_of_type(self.context, EvaluationContext):
            raise ValueError("context must be an EvaluationContext.")
        if not is_of_type(self.granted_decision, ReceptorEligibilityDecision):
            raise ValueError("granted_decision must be a ReceptorEligibilityDecision.")
        if self.granted_decision.context != self.context:
            raise StructureLeakageError(
                reason="the granted decision belongs to a different context",
                context_id=self.context.context_id,
            )
        if self.granted_decision.policy_id != self.policy_id:
            raise StructureLeakageError(
                reason="the granted decision cites a different policy",
                context_id=self.context.context_id,
            )

        if (
            not is_of_type(self.eligible_receptors, tuple)
            or not self.eligible_receptors
        ):
            raise ValueError("eligible_receptors must be a non-empty tuple.")
        allowed = set(self.granted_decision.eligible_origin_keys)
        excluded = set(self.granted_decision.excluded_origin_keys) | set(
            self.granted_decision.excluded_derivative_keys
        )
        seen: set[str] = set()
        for receptor in self.eligible_receptors:
            if not is_of_type(receptor, ExternalIdentifier):
                raise ValueError(
                    "Every eligible_receptors item must be an ExternalIdentifier."
                )
            key = _identifier_key(receptor)
            if key in excluded:
                raise StructureLeakageError(
                    reason="the plan pool contains an excluded receptor",
                    context_id=self.context.context_id,
                    evidence=(key,),
                )
            if key not in allowed:
                raise StructureLeakageError(
                    reason="the plan pool contains a receptor the policy did not grant",
                    context_id=self.context.context_id,
                    evidence=(key,),
                )
            if key in seen:
                raise StructureLeakageError(
                    reason="the plan pool repeats a receptor",
                    context_id=self.context.context_id,
                    evidence=(key,),
                )
            seen.add(key)

        if not is_of_type(self.requests, tuple) or not self.requests:
            raise ValueError("requests must be a non-empty tuple.")
        identifiers: set[str] = set()
        pairs: set[tuple[str, str]] = set()
        for request in self.requests:
            if not is_of_type(request, StructuralExecutionRequest):
                raise ValueError(
                    "Every requests item must be a StructuralExecutionRequest."
                )
            if request.request_id in identifiers:
                raise StructureLeakageError(
                    reason="the plan repeats a request identifier",
                    context_id=self.context.context_id,
                    evidence=(request.request_id,),
                )
            identifiers.add(request.request_id)
            if request.context != self.context:
                raise StructureLeakageError(
                    reason="a request belongs to a different context than its plan",
                    context_id=self.context.context_id,
                    evidence=(request.request_id,),
                )
            receptor_key = _identifier_key(request.clearance.receptor)
            if receptor_key not in seen:
                raise StructureLeakageError(
                    reason="a request cites a receptor outside the eligible pool",
                    context_id=self.context.context_id,
                    evidence=(request.request_id, receptor_key),
                )
            execution_key = (
                request.chain_id if request.chain_id is not None else receptor_key
            )
            pair = (request.compound.compound_id, execution_key)
            if pair in pairs:
                raise StructureLeakageError(
                    reason="the plan repeats a compound/receptor execution pair",
                    context_id=self.context.context_id,
                    evidence=(pair[0], pair[1]),
                )
            pairs.add(pair)

    def record(self) -> dict[str, object]:
        """Return a deterministic, serialization-ready plan record."""
        return {
            "plan_id": self.plan_id,
            "policy_id": self.policy_id,
            "context_id": self.context.context_id,
            "eligible_receptors": [
                _identifier_key(item) for item in self.eligible_receptors
            ],
            "requests": [
                {
                    "request_id": request.request_id,
                    "compound_id": request.compound.compound_id,
                    "receptor": _identifier_key(request.clearance.receptor),
                    **(
                        {"chain_id": request.chain_id}
                        if request.chain_id is not None
                        else {}
                    ),
                }
                for request in self.requests
            ],
        }

    def fingerprint(self) -> str:
        """Return the SHA-256 digest of the canonical plan record."""
        return hashlib.sha256(
            json.dumps(self.record(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


def grant_clearance(
    *,
    eligibility: ReceptorEligibilitySet,
    context: EvaluationContext,
    receptor: ExternalIdentifier,
) -> ReceptorClearance:
    """Grant one receptor clearance by consulting the policy decisions."""
    if not is_of_type(eligibility, ReceptorEligibilitySet):
        raise StructureLeakageError(
            reason="eligibility must be a ReceptorEligibilitySet"
        )
    decision = eligibility.for_context(context)
    return ReceptorClearance(decision=decision, receptor=receptor)


def plan_structural_execution(
    *,
    plan_id: str,
    eligibility: ReceptorEligibilitySet,
    context: EvaluationContext,
    compound_ids: tuple[str, ...],
    receptor_pool: tuple[ExternalIdentifier, ...],
    receptor_of: Mapping[str, ExternalIdentifier],
) -> StructuralExecutionPlan:
    """Plan receptor-dependent execution for one evaluation context.

    Every compound must name its receptor explicitly. There is no first-eligible
    fallback: an implicit choice would make the scientific pairing depend on
    pool ordering and would hide the receptor decision from the plan record.
    """
    _clean_id("plan_id", plan_id)
    if not is_of_type(eligibility, ReceptorEligibilitySet):
        raise StructureLeakageError(
            reason="eligibility must be a ReceptorEligibilitySet"
        )
    if not is_of_type(context, EvaluationContext):
        raise StructureLeakageError(reason="context must be an EvaluationContext")
    if not is_of_type(compound_ids, tuple) or not compound_ids:
        raise ValueError("compound_ids must be a non-empty tuple.")
    if len(set(compound_ids)) != len(compound_ids):
        raise ValueError("compound_ids must not contain duplicates.")
    if not is_of_type(receptor_pool, tuple) or not receptor_pool:
        raise ValueError("receptor_pool must be a non-empty tuple.")
    if not is_of_type(receptor_of, Mapping) or not receptor_of:
        raise ValueError(
            "receptor_of must be a non-empty mapping of compound -> receptor."
        )
    if set(receptor_of) != set(compound_ids):
        missing = sorted(set(compound_ids) - set(receptor_of))
        extra = sorted(set(receptor_of) - set(compound_ids))
        raise ValueError(
            f"receptor_of must cover exactly the planned compounds; "
            f"missing={missing} extra={extra}"
        )
    if not all(is_of_type(item, ExternalIdentifier) for item in receptor_of.values()):
        raise ValueError("receptor_of values must be ExternalIdentifier instances.")

    decision = eligibility.for_context(context)
    excluded = set(decision.excluded_identifiers) | set(
        decision.excluded_derivative_identifiers_all
    )
    eligible = tuple(
        receptor
        for receptor in sorted(receptor_pool, key=lambda item: _identifier_key(item))
        if _identifier_key(receptor) not in excluded
    )
    if not eligible:
        raise StructureLeakageError(
            reason="no receptor remains eligible after the leakage exclusion",
            context_id=context.context_id,
        )

    requests: list[StructuralExecutionRequest] = []
    for index, compound_id in enumerate(sorted(compound_ids), start=1):
        receptor = receptor_of[compound_id]
        if _identifier_key(receptor) not in {
            _identifier_key(item) for item in eligible
        }:
            raise StructureLeakageError(
                reason="the explicitly requested receptor is not eligible in this context",
                context_id=context.context_id,
                evidence=(compound_id, _identifier_key(receptor)),
            )
        clearance = ReceptorClearance(decision=decision, receptor=receptor)
        requests.append(
            StructuralExecutionRequest(
                request_id=f"request_{index:06d}",
                compound=CompoundIdentity(
                    compound_id=compound_id, preferred_name=compound_id
                ),
                clearance=clearance,
            )
        )

    return StructuralExecutionPlan(
        plan_id=plan_id,
        context=context,
        policy_id=eligibility.policy_id,
        eligible_receptors=eligible,
        requests=tuple(requests),
        granted_decision=decision,
    )


_CHAIN_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _chain_identifier(receptor: ExternalIdentifier) -> str:
    """Return the chain id from an explicit ``structure_chain`` identifier."""
    if not is_of_type(receptor, ExternalIdentifier):
        raise ValueError("receptor must be an ExternalIdentifier.")
    if receptor.namespace.casefold() != "structure_chain":
        raise ValueError(
            "chain-level planning requires structure_chain receptor identifiers."
        )
    if _CHAIN_ID_PATTERN.fullmatch(receptor.value) is None:
        raise ValueError("chain identifier has an unsupported form.")
    return receptor.value


@dataclass(frozen=True, slots=True, kw_only=True)
class ChainExecutionKey:
    """Deterministic identity of one compound/chain/seed execution."""

    compound_id: str
    chain_id: str
    seed: int

    def __post_init__(self) -> None:
        """Validate the key without rewriting source identifiers."""
        if not is_of_type(self.compound_id, str) or not self.compound_id.strip():
            raise ValueError("compound_id must be a non-empty string.")
        if self.compound_id != self.compound_id.strip():
            raise ValueError("compound_id must not contain surrounding whitespace.")
        if (
            not is_of_type(self.chain_id, str)
            or _CHAIN_ID_PATTERN.fullmatch(self.chain_id) is None
        ):
            raise ValueError("chain_id must be a non-empty chain identifier.")
        if (
            isinstance(self.seed, bool)
            or not is_of_type(self.seed, int)
            or self.seed < 0
        ):
            raise ValueError("seed must be a non-negative integer.")

    @property
    def key(self) -> str:
        """Return the canonical execution key."""
        return f"{self.compound_id}|{self.chain_id}|{self.seed}"

    def record(self) -> dict[str, object]:
        """Return a serialization-ready key record."""
        return {
            "compound_id": self.compound_id,
            "chain_id": self.chain_id,
            "seed": self.seed,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ContextChainRecordKey:
    """Deterministic identity of one context/compound/chain record."""

    context_id: str
    compound_id: str
    chain_id: str

    def __post_init__(self) -> None:
        """Validate the context-level key."""
        if not is_of_type(self.context_id, str) or not self.context_id.strip():
            raise ValueError("context_id must be a non-empty string.")
        if not is_of_type(self.compound_id, str) or not self.compound_id.strip():
            raise ValueError("compound_id must be a non-empty string.")
        if (
            not is_of_type(self.chain_id, str)
            or _CHAIN_ID_PATTERN.fullmatch(self.chain_id) is None
        ):
            raise ValueError("chain_id must be a non-empty chain identifier.")

    @property
    def key(self) -> str:
        """Return the canonical context-record key."""
        return f"{self.context_id}|{self.compound_id}|{self.chain_id}"


def plan_chain_structural_execution(
    *,
    plan_id: str,
    eligibility: ReceptorEligibilitySet,
    context: EvaluationContext,
    compound_ids: tuple[str, ...],
    receptor_pool: tuple[ExternalIdentifier, ...],
    origin_of_chain: Mapping[str, ExternalIdentifier],
) -> StructuralExecutionPlan:
    """Plan every eligible compound x chain pair for one context.

    This is the chain-level counterpart of :func:`plan_structural_execution`.
    Each chain must be an explicit ``structure_chain`` identifier; the origin
    mapping supplies the policy-authorized ``pdb_entry`` identifier. No
    first-eligible fallback or entry-level collapse is permitted.
    """
    _clean_id("plan_id", plan_id)
    if not is_of_type(eligibility, ReceptorEligibilitySet):
        raise StructureLeakageError(
            reason="eligibility must be a ReceptorEligibilitySet"
        )
    if not is_of_type(context, EvaluationContext):
        raise StructureLeakageError(reason="context must be an EvaluationContext")
    if not is_of_type(compound_ids, tuple) or not compound_ids:
        raise ValueError("compound_ids must be a non-empty tuple.")
    if len(set(compound_ids)) != len(compound_ids):
        raise ValueError("compound_ids must not contain duplicates.")
    if not is_of_type(receptor_pool, tuple) or not receptor_pool:
        raise ValueError("receptor_pool must be a non-empty tuple.")
    if len({_identifier_key(item) for item in receptor_pool}) != len(receptor_pool):
        raise ValueError("receptor_pool must not contain duplicates.")
    chain_ids = tuple(_chain_identifier(receptor) for receptor in receptor_pool)
    if set(chain_ids) != set(origin_of_chain):
        raise ValueError("origin_of_chain must cover exactly the receptor chain pool.")
    if not all(
        is_of_type(item, ExternalIdentifier) for item in origin_of_chain.values()
    ):
        raise ValueError("origin_of_chain values must be ExternalIdentifier instances.")

    decision = eligibility.for_context(context)
    excluded = set(decision.excluded_identifiers) | set(
        decision.excluded_derivative_identifiers_all
    )
    eligible_chains = tuple(
        receptor
        for receptor in sorted(receptor_pool, key=_identifier_key)
        if _identifier_key(origin_of_chain[_chain_identifier(receptor)]) not in excluded
    )
    if not eligible_chains:
        raise StructureLeakageError(
            reason="no receptor remains eligible after the leakage exclusion",
            context_id=context.context_id,
        )
    eligible_origins = tuple(
        sorted(
            {
                _identifier_key(
                    origin_of_chain[_chain_identifier(receptor)]
                ): origin_of_chain[_chain_identifier(receptor)]
                for receptor in eligible_chains
            }.values(),
            key=_identifier_key,
        )
    )

    requests: list[StructuralExecutionRequest] = []
    serial = 0
    for compound_id in sorted(compound_ids):
        compound = CompoundIdentity(compound_id=compound_id, preferred_name=compound_id)
        for receptor in eligible_chains:
            chain_id = _chain_identifier(receptor)
            origin = origin_of_chain[chain_id]
            serial += 1
            requests.append(
                StructuralExecutionRequest(
                    request_id=f"request_{serial:06d}",
                    compound=compound,
                    clearance=ReceptorClearance(decision=decision, receptor=origin),
                    chain_id=chain_id,
                )
            )

    return StructuralExecutionPlan(
        plan_id=plan_id,
        context=context,
        policy_id=eligibility.policy_id,
        eligible_receptors=eligible_origins,
        requests=tuple(requests),
        granted_decision=decision,
    )


def chain_execution_keys(
    plan: StructuralExecutionPlan,
    *,
    seeds: tuple[int, ...],
) -> tuple[ChainExecutionKey, ...]:
    """Return deterministic ``(compound, chain, seed)`` execution keys."""
    if not is_of_type(plan, StructuralExecutionPlan):
        raise ValueError("plan must be a StructuralExecutionPlan.")
    if not is_of_type(seeds, tuple) or not seeds:
        raise ValueError("seeds must be a non-empty tuple.")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must not contain duplicates.")
    keys: list[ChainExecutionKey] = []
    for request in plan.requests:
        if request.chain_id is None:
            raise ValueError("chain_execution_keys requires requests with chain_id.")
        chain_id = request.chain_id
        for seed in seeds:
            keys.append(
                ChainExecutionKey(
                    compound_id=request.compound.compound_id,
                    chain_id=chain_id,
                    seed=seed,
                )
            )
    keys.sort(key=lambda item: (item.compound_id, item.chain_id, item.seed))
    if len({item.key for item in keys}) != len(keys):
        raise StructureLeakageError(
            reason="chain execution keys are not unique",
            context_id=plan.context.context_id,
        )
    return tuple(keys)


def context_chain_record_keys(
    plan: StructuralExecutionPlan,
) -> tuple[ContextChainRecordKey, ...]:
    """Return deterministic ``(context, compound, chain)`` record keys."""
    if not is_of_type(plan, StructuralExecutionPlan):
        raise ValueError("plan must be a StructuralExecutionPlan.")
    keys: set[ContextChainRecordKey] = set()
    for request in plan.requests:
        if request.chain_id is None:
            raise ValueError(
                "context_chain_record_keys requires requests with chain_id."
            )
        keys.add(
            ContextChainRecordKey(
                context_id=plan.context.context_id,
                compound_id=request.compound.compound_id,
                chain_id=request.chain_id,
            )
        )
    return tuple(
        sorted(
            keys, key=lambda item: (item.context_id, item.compound_id, item.chain_id)
        )
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class StructuralExecutionPlanSet:
    """A set of plans that must be unique per ``(plan_id, context_id)``.

    A plan set is the unit a caller submits for execution. Duplicate identifiers
    would make request provenance ambiguous, so they are rejected here instead of
    being merged or overwritten.
    """

    plans: tuple[StructuralExecutionPlan, ...]

    def __post_init__(self) -> None:
        """Reject empty, duplicated or non-plan members."""
        if not is_of_type(self.plans, tuple) or not self.plans:
            raise ValueError("plans must be a non-empty tuple.")
        seen: set[tuple[str, str]] = set()
        for plan in self.plans:
            if not is_of_type(plan, StructuralExecutionPlan):
                raise ValueError("every plans item must be a StructuralExecutionPlan.")
            key = (plan.plan_id, plan.context.context_id)
            if key in seen:
                raise ValueError(
                    "a plan set must not repeat (plan_id, context_id): "
                    f"{key[0]}/{key[1]}"
                )
            seen.add(key)

    def record(self) -> dict[str, object]:
        """Return a deterministic serialization record."""
        return {
            "plans": [
                {
                    "plan_id": plan.plan_id,
                    "context_id": plan.context.context_id,
                    "fingerprint": plan.fingerprint(),
                }
                for plan in self.plans
            ]
        }

    def fingerprint(self) -> str:
        """Return the SHA-256 digest of the canonical plan-set record."""
        return hashlib.sha256(
            json.dumps(self.record(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
