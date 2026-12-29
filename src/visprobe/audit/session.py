"""Deterministic multi-tier AuditSession engine (core statistical guardrail).

This module enforces all statistical and operational invariants of a VisProbe
multi-tier regression audit so an autonomous agent (rule-based, scripted, or
LLM-driven) can freely choose exploration strategy via the 6 deterministic
tools without ever violating statistical validity or budget limits:

1. **Seed-locked shared sampling order**: At initialization, the canonical
   item population is permuted once by ``seed`` and shared across all tiers.
   Rationale:
     - Enables zero-cost baseline-A cache reuse across tiers (1 new API call
       per item instead of 2 on subsequent tiers).
     - Preserves exact marginal finite-population hypergeometric distributions
       within every tier.
     - Preserves the global family-wise decision-error bound ``<= global_alpha``
       via the union bound without requiring independence across tiers or
       checkpoints.
     - Prevents item cherry-picking, peeking at unsampled records, or post-hoc
       reordering.
2. **Unified testing and alpha accounting**: Every ``evaluate_checkpoint``
   call passes through :meth:`TierAlphaLedger.evaluate_checkpoint`, ensuring
   the exact alpha threshold used by the hypergeometric test matches the
   pre-allocated ledger entry and preventing duplicate checkpoint tests or
   alpha overspend.
3. **Checkpoint and budget discipline**: Checkpoints must be sampled strictly
   in order with mandatory evaluation before advancing; API call budgets are
   checked atomically before sampling or health checks.
4. **Immutable engine verdicts and guarded finalization**: ``finalize_audit``
   is only permitted when every tier is decided, remaining budget cannot cover
   any undecided tier's next checkpoint (and no sampled checkpoint awaits
   evaluation), or a pre-sampling health check flagged an unhealthy environment.
5. **Locked pre-sampling health check**: ``run_health_check`` uses a
   session-preset sample size, may execute at most once strictly before any
   tier checkpoint sampling begins, cannot overwrite an existing health
   verdict, and blocks further sampling if the environment is ``UNHEALTHY``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from visprobe.audit.budget import BudgetExceededError, BudgetGuard
from visprobe.audit.replay import (
    REPLAY_SCOPE_NOTE,
    STOPPING_BIAS_NOTE,
    FrozenRecord,
    compute_paired_metrics,
)
from visprobe.clients.cache import redact_sensitive_text, runtime_env_secrets
from visprobe.stats.sequential import (
    AuditConfig,
    Decision,
    TierAlphaLedger,
)

SHARED_PERMUTATION_RATIONALE: str = (
    "All degradation tiers share a single seed-locked without-replacement "
    "permutation of the canonical item population. This enables zero-cost "
    "baseline-A cache reuse across tiers, preserves exact marginal "
    "hypergeometric validity within each tier, maintains the global "
    "family-wise error bound <= global_alpha via the union bound without "
    "requiring cross-tier independence, and prevents cherry-picking or "
    "peeking at unsampled items."
)

DEFAULT_HEALTH_CHECK_SAMPLE_SIZE: int = 20
DEFAULT_HEALTH_CHECK_MAX_SAMPLE: int = 40
DEFAULT_MIN_HEALTH_BASELINE_ACCURACY: float = 0.50
DEFAULT_MIN_HEALTH_PARSE_RATE: float = 0.90
MAX_INSPECT_REGRESSIONS_LIMIT: int = 50


class GuardrailViolationError(RuntimeError):
    """Raised when a tool call violates an AuditSession guardrail invariant."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code: str = code
        self.message: str = message


@runtime_checkable
class FrozenRecordSource(Protocol):
    """Protocol for equivalent data sources supplying multi-tier FrozenRecords."""

    def get_records(self) -> Sequence[FrozenRecord]:
        """Return frozen paired evaluation records across tiers."""
        ...


def _require_int(name: str, value: object) -> int:
    """Validate that ``value`` is a built-in integer (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    return value


def _require_non_empty_str(name: str, value: object) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}.")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _normalize_record_source(
    source: Sequence[FrozenRecord] | Mapping[str, Sequence[FrozenRecord]] | FrozenRecordSource,
) -> list[FrozenRecord]:
    """Normalize a flat sequence, tier mapping, or record source into a list."""
    if isinstance(source, FrozenRecordSource):
        raw = source.get_records()
        return _normalize_record_source(raw)
    if isinstance(source, Mapping):
        flattened: list[FrozenRecord] = []
        for tier_key, tier_recs in source.items():
            if not isinstance(tier_key, str) or not tier_key.strip():
                raise ValueError(f"Tier key must be a non-empty string, got {tier_key!r}.")
            if isinstance(tier_recs, (str, bytes)) or not isinstance(tier_recs, Sequence):
                raise TypeError(
                    f"Records for tier {tier_key!r} must be a sequence of FrozenRecord."
                )
            for idx, rec in enumerate(tier_recs):
                if not isinstance(rec, FrozenRecord):
                    raise TypeError(
                        f"Record {tier_key!r}[{idx}] must be a FrozenRecord, "
                        f"got {type(rec).__name__}."
                    )
                if rec.tier != tier_key:
                    raise ValueError(
                        f"Record {rec.item_id!r} under key {tier_key!r} has mismatched "
                        f"tier attribute {rec.tier!r}."
                    )
                flattened.append(rec)
        return flattened
    if isinstance(source, (str, bytes)) or not isinstance(source, Sequence):
        raise TypeError(
            "records must be a sequence of FrozenRecord, a mapping of tier -> records, "
            f"or a FrozenRecordSource, got {type(source).__name__}."
        )
    result: list[FrozenRecord] = []
    for idx, rec in enumerate(source):
        if not isinstance(rec, FrozenRecord):
            raise TypeError(
                f"records[{idx}] must be a FrozenRecord, got {type(rec).__name__}."
            )
        result.append(rec)
    return result


@dataclass
class _TierRuntimeState:
    """Mutable internal state tracked by :class:`AuditSession` for one tier."""

    tier_id: str
    config: AuditConfig
    n_sampled: int = 0
    k_observed: int = 0
    reached_checkpoint_index: int | None = None
    evaluated_checkpoint_index: int | None = None
    decision: str = "PENDING"
    stopped_reason: str | None = None
    new_a_calls: int = 0
    cached_a_hits: int = 0
    b_calls: int = 0
    trajectory: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_decided(self) -> bool:
        """Return ``True`` once a terminal verdict has been recorded."""
        return self.decision in {
            str(Decision.PASS),
            str(Decision.FAIL),
            str(Decision.INCONCLUSIVE),
        }

    @property
    def pending_evaluation(self) -> bool:
        """Return ``True`` when the latest sampled checkpoint awaits evaluation."""
        return (
            self.reached_checkpoint_index is not None
            and self.reached_checkpoint_index != self.evaluated_checkpoint_index
        )

    @property
    def checkpoints_exhausted(self) -> bool:
        """Return ``True`` once the final checkpoint has been sampled."""
        return self.reached_checkpoint_index == self.config.num_checkpoints - 1

    @property
    def next_checkpoint_index(self) -> int | None:
        """Return the index of the next unsampled checkpoint, or ``None``."""
        if self.is_decided:
            return None
        if self.reached_checkpoint_index is None:
            return 0
        nxt = self.reached_checkpoint_index + 1
        return nxt if nxt < self.config.num_checkpoints else None


class AuditSession:
    """Deterministic multi-tier auditing state machine and guardrail engine.

    Exposes exactly 6 JSON-serializable tool methods intended for agent control:
        - :meth:`get_audit_state`
        - :meth:`run_health_check`
        - :meth:`sample_next_checkpoint`
        - :meth:`evaluate_checkpoint`
        - :meth:`inspect_regressions`
        - :meth:`finalize_audit`

    All statistical decisions, sampling order, budget limits, and alpha spending
    are owned and enforced strictly by this engine.
    """

    def __init__(
        self,
        records: Sequence[FrozenRecord] | Mapping[str, Sequence[FrozenRecord]] | FrozenRecordSource,
        *,
        tier_checkpoints: Mapping[str, Sequence[int]] | Sequence[int],
        tier_alpha_allocations: Mapping[str, Sequence[float]],
        tolerance: float = 0.05,
        global_alpha: float = 0.05,
        call_budget: int = 600,
        seed: int = 0,
        data_source: str = "FROZEN",
        tier_order: Sequence[str] | None = None,
        expected_population_size: int | None = None,
        health_check_sample_size: int | None = None,
        health_check_max_sample: int = DEFAULT_HEALTH_CHECK_MAX_SAMPLE,
        min_health_baseline_accuracy: float = DEFAULT_MIN_HEALTH_BASELINE_ACCURACY,
        min_health_parse_rate: float = DEFAULT_MIN_HEALTH_PARSE_RATE,
        valid_parse_rate: float = 1.0,
        repeat_disagreement_rate: float = 0.0,
    ) -> None:
        """Initialize and lock a deterministic multi-tier audit session.

        Args:
            records: Frozen paired evaluation records covering all configured tiers.
            tier_checkpoints: Either a shared strictly increasing sequence of
                checkpoint sample sizes for all tiers, or a per-tier mapping.
            tier_alpha_allocations: Mapping from ``tier_id`` to strictly positive
                per-checkpoint two-sided alpha allocations whose grand sum does
                not exceed ``global_alpha``.
            tolerance: Maximum acceptable population regression rate in ``[0, 1)``.
            global_alpha: Global family-wise decision-error upper bound in ``(0, 1)``.
            call_budget: Hard ceiling on uncached API calls (``>= 0``).
            seed: Deterministic seed locking the shared without-replacement
                sampling permutation across all tiers.
            data_source: Explicit data provenance label (e.g., ``"SYNTHETIC"``
                or ``"FROZEN"``).
            tier_order: Optional explicit exploration ordering of configured tiers
                (defaults to insertion order of ``tier_alpha_allocations``).
            expected_population_size: Optional pre-specified finite population size
                ``N``; when provided, initialization fails unless every configured
                tier has exactly ``expected_population_size`` unique items.
            health_check_sample_size: Session-locked prefix sample size used by
                :meth:`run_health_check`. Defaults to
                ``min(DEFAULT_HEALTH_CHECK_SAMPLE_SIZE, health_check_max_sample, N)``.
            health_check_max_sample: Upper bound on ``health_check_sample_size``.
            min_health_baseline_accuracy: Minimum baseline-A accuracy required
                for health check to report ``"HEALTHY"``.
            min_health_parse_rate: Minimum valid parse rate required for health
                check to report ``"HEALTHY"``.
            valid_parse_rate: Observed valid parse rate for this data source
                (``1.0`` for clean frozen records; configurable for fault tests).
            repeat_disagreement_rate: Observed repeat-call jitter rate for this
                data source (``0.0`` for deterministic frozen records).

        Raises:
            TypeError: If arguments have invalid types.
            ValueError: If records are incomplete, inconsistent across tiers, or
                numeric bounds are violated.
            AlphaBudgetExceededError: If total allocated alpha exceeds ``global_alpha``.
        """
        validated_seed = _require_int("seed", seed)
        if validated_seed < 0:
            raise ValueError(f"seed must be >= 0, got {validated_seed}.")

        validated_budget = _require_int("call_budget", call_budget)
        if validated_budget < 0:
            raise ValueError(f"call_budget must be >= 0, got {validated_budget}.")

        validated_expected_pop: int | None = None
        if expected_population_size is not None:
            validated_expected_pop = _require_int(
                "expected_population_size", expected_population_size
            )
            if validated_expected_pop < 1:
                raise ValueError(
                    f"expected_population_size must be >= 1, got {validated_expected_pop}."
                )

        max_hc = _require_int("health_check_max_sample", health_check_max_sample)
        if max_hc < 1:
            raise ValueError(f"health_check_max_sample must be >= 1, got {max_hc}.")

        requested_hc_size: int | None = None
        if health_check_sample_size is not None:
            requested_hc_size = _require_int(
                "health_check_sample_size", health_check_sample_size
            )
            if requested_hc_size < 1:
                raise ValueError(
                    f"health_check_sample_size must be >= 1, got {requested_hc_size}."
                )

        for rate_name, rate_val in (
            ("min_health_baseline_accuracy", min_health_baseline_accuracy),
            ("min_health_parse_rate", min_health_parse_rate),
            ("valid_parse_rate", valid_parse_rate),
            ("repeat_disagreement_rate", repeat_disagreement_rate),
        ):
            if isinstance(rate_val, bool) or not isinstance(rate_val, (int, float)):
                raise TypeError(
                    f"{rate_name} must be numeric, got {type(rate_val).__name__}."
                )
            fval = float(rate_val)
            if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
                raise ValueError(f"{rate_name} must lie in [0.0, 1.0], got {rate_val}.")

        _require_non_empty_str("data_source", data_source)

        # Freeze and validate global alpha allocations immediately.
        self._ledger: TierAlphaLedger = TierAlphaLedger(
            tier_allocations=tier_alpha_allocations,
            global_alpha=global_alpha,
        )

        configured_tiers = self._ledger.tiers
        if tier_order is None:
            resolved_order = configured_tiers
        else:
            if isinstance(tier_order, (str, bytes)) or not isinstance(tier_order, Sequence):
                raise TypeError("tier_order must be a sequence of tier identifiers.")
            resolved_order = tuple(_require_non_empty_str("tier_order item", t) for t in tier_order)
            if len(set(resolved_order)) != len(resolved_order):
                raise ValueError("tier_order must not contain duplicates.")
            if set(resolved_order) != set(configured_tiers):
                raise ValueError(
                    f"tier_order {list(resolved_order)} must match configured tiers "
                    f"{list(configured_tiers)}."
                )
        self._tier_order: tuple[str, ...] = resolved_order

        # Normalize checkpoints per tier.
        per_tier_checkpoints: dict[str, tuple[int, ...]] = {}
        if isinstance(tier_checkpoints, Mapping):
            if set(tier_checkpoints.keys()) != set(configured_tiers):
                raise ValueError(
                    f"tier_checkpoints keys {sorted(tier_checkpoints.keys())} must match "
                    f"tier_alpha_allocations keys {sorted(configured_tiers)}."
                )
            for tid in self._tier_order:
                cps = tier_checkpoints[tid]
                if isinstance(cps, (str, bytes)) or not isinstance(cps, Sequence):
                    raise TypeError(f"Checkpoints for tier {tid!r} must be a sequence of ints.")
                per_tier_checkpoints[tid] = tuple(_require_int("checkpoint", c) for c in cps)
        elif isinstance(tier_checkpoints, Sequence) and not isinstance(
            tier_checkpoints, (str, bytes)
        ):
            shared_cps = tuple(_require_int("checkpoint", c) for c in tier_checkpoints)
            for tid in self._tier_order:
                per_tier_checkpoints[tid] = shared_cps
        else:
            raise TypeError(
                "tier_checkpoints must be a sequence of ints or a mapping of tier -> checkpoints."
            )

        # Normalize and validate frozen records across all configured tiers.
        flat_records = _normalize_record_source(records)
        grouped: dict[str, dict[str, FrozenRecord]] = {tid: {} for tid in self._tier_order}
        for rec in flat_records:
            if rec.tier not in grouped:
                continue
            tier_map = grouped[rec.tier]
            if rec.item_id in tier_map:
                raise ValueError(
                    f"Duplicate item_id {rec.item_id!r} found in tier {rec.tier!r}."
                )
            tier_map[rec.item_id] = rec

        for tid in self._tier_order:
            if not grouped[tid]:
                raise ValueError(f"No frozen records found for configured tier {tid!r}.")

        reference_tier = self._tier_order[0]
        canonical_ids = sorted(grouped[reference_tier].keys())
        canonical_id_set = set(canonical_ids)
        population_size = len(canonical_ids)

        for tid in self._tier_order[1:]:
            tid_ids = set(grouped[tid].keys())
            if tid_ids != canonical_id_set:
                raise ValueError(
                    f"Tier {tid!r} item_id set (size={len(tid_ids)}) does not match "
                    f"reference tier {reference_tier!r} (size={population_size}); "
                    "all tiers in a multi-tier session must share the same finite population."
                )
            for item_id in canonical_ids:
                if grouped[tid][item_id].a_correct != grouped[reference_tier][item_id].a_correct:
                    raise ValueError(
                        f"Inconsistent baseline a_correct for item_id {item_id!r} between "
                        f"tier {reference_tier!r} and tier {tid!r}."
                    )

        if validated_expected_pop is not None and population_size != validated_expected_pop:
            raise ValueError(
                f"Actual record population_size ({population_size}) does not match "
                f"expected_population_size ({validated_expected_pop})."
            )

        effective_max_hc = min(max_hc, population_size)
        if requested_hc_size is None:
            resolved_hc_size = min(DEFAULT_HEALTH_CHECK_SAMPLE_SIZE, effective_max_hc)
        else:
            if requested_hc_size > effective_max_hc:
                raise ValueError(
                    f"health_check_sample_size must lie in [1, {effective_max_hc}], "
                    f"got {requested_hc_size}."
                )
            resolved_hc_size = requested_hc_size

        # Lock one shared permutation for all tiers using seed.
        rng = np.random.default_rng(validated_seed)
        perm = rng.permutation(population_size)
        self._ordered_item_ids: tuple[str, ...] = tuple(
            canonical_ids[int(i)] for i in perm
        )
        self._baseline_a_by_index: tuple[bool, ...] = tuple(
            grouped[reference_tier][item_id].a_correct for item_id in self._ordered_item_ids
        )
        self._tier_records: dict[str, tuple[FrozenRecord, ...]] = {
            tid: tuple(grouped[tid][item_id] for item_id in self._ordered_item_ids)
            for tid in self._tier_order
        }

        # Build per-tier AuditConfigs strictly bound to the frozen TierAlphaLedger.
        self._tiers: dict[str, _TierRuntimeState] = {}
        for tid in self._tier_order:
            cfg = self._ledger.build_tier_config(
                tier_id=tid,
                population_size=population_size,
                checkpoints=per_tier_checkpoints[tid],
                tolerance=tolerance,
            )
            self._tiers[tid] = _TierRuntimeState(tier_id=tid, config=cfg)

        self._population_size: int = population_size
        self._tolerance: float = self._tiers[reference_tier].config.tolerance
        self._k_accept_max: int = self._tiers[reference_tier].config.k_accept_max
        self._seed: int = validated_seed
        self._data_source: str = data_source.strip()
        self._budget: BudgetGuard = BudgetGuard(limit=validated_budget)
        self._cached_baseline_a: set[str] = set()
        self._health_check_max_sample: int = effective_max_hc
        self._health_check_sample_size: int = resolved_hc_size
        self._min_health_baseline_accuracy: float = float(min_health_baseline_accuracy)
        self._min_health_parse_rate: float = float(min_health_parse_rate)
        self._valid_parse_rate: float = float(valid_parse_rate)
        self._repeat_disagreement_rate: float = float(repeat_disagreement_rate)
        self._health_check_result: dict[str, Any] | None = None
        self._health_check_calls: int = 0
        self._baseline_a_calls: int = 0
        self._degraded_b_calls: int = 0
        self._trajectory: list[dict[str, Any]] = []
        self._finalized: bool = False
        self._final_report: dict[str, Any] | None = None

    @classmethod
    def from_tier_configs(
        cls,
        records: Sequence[FrozenRecord] | Mapping[str, Sequence[FrozenRecord]] | FrozenRecordSource,
        *,
        tier_configs: Mapping[str, AuditConfig],
        global_alpha: float = 0.05,
        call_budget: int = 600,
        seed: int = 0,
        data_source: str = "FROZEN",
        tier_order: Sequence[str] | None = None,
        health_check_sample_size: int | None = None,
        health_check_max_sample: int = DEFAULT_HEALTH_CHECK_MAX_SAMPLE,
    ) -> AuditSession:
        """Construct an :class:`AuditSession` from existing per-tier :class:`AuditConfig`s.

        Strictly validates that all provided ``tier_configs`` share the same
        ``population_size`` and ``tolerance``, and that the actual record
        population across every configured tier equals that ``population_size``.
        """
        if not isinstance(tier_configs, Mapping) or len(tier_configs) == 0:
            raise ValueError("tier_configs must be a non-empty mapping.")
        population_sizes: set[int] = set()
        tolerances: set[float] = set()
        checkpoints_map: dict[str, tuple[int, ...]] = {}
        allocs_map: dict[str, tuple[float, ...]] = {}
        for tid, cfg in tier_configs.items():
            if not isinstance(cfg, AuditConfig):
                raise TypeError(
                    f"Config for tier {tid!r} must be an AuditConfig, got {type(cfg).__name__}."
                )
            population_sizes.add(cfg.population_size)
            tolerances.add(cfg.tolerance)
            checkpoints_map[tid] = tuple(cfg.checkpoints)
            allocs_map[tid] = tuple(cfg.alpha_allocations)
        if len(population_sizes) != 1:
            raise ValueError(
                "All tier configs must share the same population_size, "
                f"got {sorted(population_sizes)}."
            )
        if len(tolerances) != 1:
            raise ValueError(
                f"All tier configs must share the same tolerance, got {sorted(tolerances)}."
            )
        expected_population_size = next(iter(population_sizes))
        return cls(
            records=records,
            tier_checkpoints=checkpoints_map,
            tier_alpha_allocations=allocs_map,
            tolerance=next(iter(tolerances)),
            global_alpha=global_alpha,
            call_budget=call_budget,
            seed=seed,
            data_source=data_source,
            tier_order=tier_order,
            expected_population_size=expected_population_size,
            health_check_sample_size=health_check_sample_size,
            health_check_max_sample=health_check_max_sample,
        )

    @property
    def is_finalized(self) -> bool:
        """Return ``True`` once :meth:`finalize_audit` has completed."""
        return self._finalized

    @property
    def final_report(self) -> dict[str, Any] | None:
        """Return a deep copy of the finalized report, or ``None`` if not finalized."""
        return copy.deepcopy(self._final_report) if self._final_report is not None else None

    @property
    def population_size(self) -> int:
        """Finite population size ``N`` shared across all configured tiers."""
        return self._population_size

    @property
    def tier_order(self) -> tuple[str, ...]:
        """Immutable exploration ordering of configured tiers."""
        return self._tier_order

    @property
    def ledger(self) -> TierAlphaLedger:
        """Read access to the underlying frozen :class:`TierAlphaLedger`."""
        return self._ledger

    @property
    def budget(self) -> BudgetGuard:
        """Read access to the underlying hard :class:`BudgetGuard`."""
        return self._budget

    @property
    def health_check_sample_size(self) -> int:
        """Session-locked prefix sample size used by :meth:`run_health_check`."""
        return self._health_check_sample_size

    def _is_unhealthy(self) -> bool:
        return (
            self._health_check_result is not None
            and self._health_check_result.get("status") == "UNHEALTHY"
        )

    def _has_started_sampling(self) -> bool:
        return any(st.n_sampled > 0 for st in self._tiers.values())

    def _require_not_finalized(self) -> None:
        if self._finalized:
            raise GuardrailViolationError(
                "SESSION_ALREADY_FINALIZED",
                "Audit session is already finalized; no further mutating actions are allowed.",
            )

    def _get_tier_state(self, tier_id: object) -> _TierRuntimeState:
        if not isinstance(tier_id, str) or not tier_id.strip():
            raise GuardrailViolationError(
                "UNKNOWN_TIER",
                f"tier_id must be a non-empty string, got {tier_id!r}.",
            )
        state = self._tiers.get(tier_id)
        if state is None:
            raise GuardrailViolationError(
                "UNKNOWN_TIER",
                f"Unknown tier_id {tier_id!r}. Configured tiers: {list(self._tier_order)}.",
            )
        return state

    def _estimate_next_checkpoint_cost(
        self,
        state: _TierRuntimeState,
    ) -> tuple[int, int, int] | None:
        """Return ``(new_a_calls, cached_a_hits, new_b_calls)`` for next checkpoint."""
        next_idx = state.next_checkpoint_index
        if next_idx is None:
            return None
        target_n = state.config.checkpoints[next_idx]
        batch_ids = self._ordered_item_ids[state.n_sampled : target_n]
        new_a = sum(1 for item_id in batch_ids if item_id not in self._cached_baseline_a)
        cached_a = len(batch_ids) - new_a
        new_b = len(batch_ids)
        return new_a, cached_a, new_b

    def _check_can_finalize(self) -> tuple[bool, str | None]:
        """Check whether guardrail conditions permit calling :meth:`finalize_audit`."""
        pending_tiers = [
            tid for tid in self._tier_order if self._tiers[tid].pending_evaluation
        ]
        if pending_tiers:
            return (
                False,
                "Cannot finalize while sampled checkpoint(s) await evaluation for "
                f"tier(s): {pending_tiers}. Call evaluate_checkpoint first.",
            )

        undecided_tiers = [
            tid for tid in self._tier_order if not self._tiers[tid].is_decided
        ]
        if not undecided_tiers:
            return True, None

        if self._is_unhealthy():
            return True, None

        affordable_undecided: list[str] = []
        for tid in undecided_tiers:
            state = self._tiers[tid]
            cost = self._estimate_next_checkpoint_cost(state)
            if cost is not None:
                needed_calls = cost[0] + cost[2]
                if self._budget.can_spend(needed_calls):
                    affordable_undecided.append(
                        f"{tid} (needs {needed_calls} calls <= {self._budget.remaining} remaining)"
                    )

        if affordable_undecided:
            return (
                False,
                "Cannot finalize prematurely: undecided tier(s) still have affordable "
                f"checkpoints: {', '.join(affordable_undecided)}.",
            )

        return True, None

    def _record_event(
        self,
        action: str,
        *,
        tier_id: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self._trajectory.append(
            {
                "event_index": len(self._trajectory),
                "action": action,
                "tier_id": tier_id,
                "budget_used": self._budget.used,
                "budget_remaining": self._budget.remaining,
                "cache_hits": self._budget.cache_hits,
                "global_alpha_spent": self._ledger.total_spent,
                "details": dict(details) if details is not None else {},
            }
        )

    # ------------------------------------------------------------------
    # Tool 1: get_audit_state
    # ------------------------------------------------------------------
    def get_audit_state(self) -> dict[str, Any]:
        """Return the current JSON-serializable audit state ledger.

        Never exposes unsampled items, item identifiers, or hidden population
        ground truth.
        """
        can_fin, block_reason = (
            (False, "Audit session is already finalized.")
            if self._finalized
            else self._check_can_finalize()
        )
        unhealthy = self._is_unhealthy()
        tiers_view: dict[str, Any] = {}
        for tid in self._tier_order:
            st = self._tiers[tid]
            next_idx = st.next_checkpoint_index
            cost = self._estimate_next_checkpoint_cost(st)
            if cost is not None and not st.pending_evaluation and not unhealthy:
                est_new_calls: int | None = cost[0] + cost[2]
                est_cache_hits: int | None = cost[1]
                affordable = self._budget.can_spend(est_new_calls)
            else:
                est_new_calls = None
                est_cache_hits = None
                affordable = False

            last_eval = st.trajectory[-1] if st.trajectory else None
            tiers_view[tid] = {
                "decision": st.decision,
                "is_decided": st.is_decided,
                "stopped_reason": st.stopped_reason,
                "n_sampled": st.n_sampled,
                "k_observed": st.k_observed,
                "observed_regression_rate": (
                    st.k_observed / st.n_sampled if st.n_sampled > 0 else None
                ),
                "reached_checkpoint_index": st.reached_checkpoint_index,
                "evaluated_checkpoint_index": st.evaluated_checkpoint_index,
                "pending_evaluation": st.pending_evaluation,
                "checkpoints": list(st.config.checkpoints),
                "next_checkpoint_index": next_idx,
                "next_checkpoint_n": (
                    st.config.checkpoints[next_idx] if next_idx is not None else None
                ),
                "next_checkpoint_estimated_new_calls": est_new_calls,
                "next_checkpoint_estimated_cache_hits": est_cache_hits,
                "next_checkpoint_affordable": affordable,
                "alpha_allocated": self._ledger.tier_allocated(tid),
                "alpha_spent": self._ledger.tier_spent(tid),
                "alpha_remaining": self._ledger.tier_remaining(tid),
                "last_p_value_pass": (
                    last_eval["p_value_pass"] if last_eval is not None else None
                ),
                "last_p_value_fail": (
                    last_eval["p_value_fail"] if last_eval is not None else None
                ),
            }

        return {
            "finalized": self._finalized,
            "data_source": self._data_source,
            "population_size": self._population_size,
            "tolerance": self._tolerance,
            "k_accept_max": self._k_accept_max,
            "tier_order": list(self._tier_order),
            "budget": self._budget.snapshot(),
            "baseline_a_cached_count": len(self._cached_baseline_a),
            "alpha_ledger": {
                "global_alpha": self._ledger.global_alpha,
                "total_allocated": self._ledger.total_allocated,
                "total_spent": self._ledger.total_spent,
                "remaining_global_alpha": self._ledger.remaining_global_alpha,
            },
            "health_check_sample_size": self._health_check_sample_size,
            "can_run_health_check": (
                not self._finalized
                and self._health_check_result is None
                and not self._has_started_sampling()
            ),
            "health_check": (
                copy.deepcopy(self._health_check_result)
                if self._health_check_result is not None
                else None
            ),
            "tiers": tiers_view,
            "can_finalize": can_fin,
            "finalize_block_reason": block_reason,
        }

    # ------------------------------------------------------------------
    # Tool 2: run_health_check
    # ------------------------------------------------------------------
    def run_health_check(self) -> dict[str, Any]:
        """Run the one-time session-locked baseline-A health check before sampling.

        Uses the session's pre-configured ``health_check_sample_size`` on the
        seed-locked prefix of baseline standard input ``A`` (never degraded arm
        ``B`` or tier regressions).

        Enforces:
            - Cannot run after session finalization.
            - Cannot be repeated or overwrite an existing health check verdict.
            - Cannot run once formal tier checkpoint sampling has begun.
            - Uncached baseline-A calls are checked atomically against the hard
              budget and cached for zero-cost reuse by subsequent tier sampling.
        """
        self._require_not_finalized()
        if self._health_check_result is not None:
            raise GuardrailViolationError(
                "HEALTH_CHECK_ALREADY_RUN",
                "Health check has already been executed for this session; "
                "repeating or overwriting an existing health verdict is prohibited.",
            )
        if self._has_started_sampling():
            raise GuardrailViolationError(
                "HEALTH_CHECK_AFTER_SAMPLING",
                "Health check must be executed before any tier checkpoint sampling begins.",
            )

        n_check = self._health_check_sample_size

        prefix_ids = self._ordered_item_ids[:n_check]
        new_a_calls = sum(
            1 for item_id in prefix_ids if item_id not in self._cached_baseline_a
        )
        cache_hits = n_check - new_a_calls

        if not self._budget.can_spend(new_a_calls):
            raise BudgetExceededError(
                f"Health check of size {n_check} requires {new_a_calls} uncached baseline-A "
                f"call(s), exceeding remaining budget {self._budget.remaining}."
            )

        if new_a_calls > 0:
            self._budget.spend(new_a_calls)
            self._health_check_calls += new_a_calls
            self._baseline_a_calls += new_a_calls
        if cache_hits > 0:
            self._budget.record_cache_hit(cache_hits)
        self._cached_baseline_a.update(prefix_ids)

        a_correct_count = sum(1 for ok in self._baseline_a_by_index[:n_check] if ok)
        baseline_acc = a_correct_count / n_check

        issues: list[str] = []
        if self._valid_parse_rate < self._min_health_parse_rate:
            issues.append(
                f"valid_parse_rate={self._valid_parse_rate:.4f} < "
                f"min={self._min_health_parse_rate:.4f}"
            )
        if baseline_acc < self._min_health_baseline_accuracy:
            issues.append(
                f"baseline_accuracy_a={baseline_acc:.4f} < "
                f"min={self._min_health_baseline_accuracy:.4f}"
            )

        status = "UNHEALTHY" if issues else "HEALTHY"
        result: dict[str, Any] = {
            "status": status,
            "sample_size": n_check,
            "baseline_accuracy_a": baseline_acc,
            "valid_parse_rate": self._valid_parse_rate,
            "repeat_disagreement_rate": self._repeat_disagreement_rate,
            "issues": issues,
            "new_calls_used": new_a_calls,
            "cache_hits": cache_hits,
            "budget_used": self._budget.used,
            "budget_remaining": self._budget.remaining,
            "note": (
                "Evaluated baseline standard input A only (no degraded arm B "
                "outcomes inspected); cached baseline-A calls are reused across tiers."
            ),
        }
        self._health_check_result = copy.deepcopy(result)
        self._record_event(
            "run_health_check",
            details={
                "sample_size": n_check,
                "status": status,
                "baseline_accuracy_a": baseline_acc,
                "new_calls_used": new_a_calls,
                "cache_hits": cache_hits,
            },
        )
        return result

    # ------------------------------------------------------------------
    # Tool 3: sample_next_checkpoint
    # ------------------------------------------------------------------
    def sample_next_checkpoint(self, tier_id: str) -> dict[str, Any]:
        """Advance ``tier_id`` to its next pre-specified checkpoint along the locked order.

        Enforces:
            - Cannot sample after session finalization.
            - Cannot sample after a health check reported ``"UNHEALTHY"``.
            - Cannot sample a tier that already has a terminal decision.
            - Cannot skip evaluating the currently reached checkpoint.
            - Cannot exceed the configured checkpoint schedule.
            - Cannot exceed remaining API call budget (atomic check).
        """
        self._require_not_finalized()
        if self._is_unhealthy():
            raise GuardrailViolationError(
                "SESSION_UNHEALTHY",
                "Health check reported UNHEALTHY; further checkpoint sampling is prohibited. "
                "Evaluate any pending checkpoint and call finalize_audit.",
            )
        state = self._get_tier_state(tier_id)

        if state.is_decided:
            raise GuardrailViolationError(
                "TIER_ALREADY_DECIDED",
                f"Tier {tier_id!r} already reached terminal decision {state.decision!r}; "
                "further sampling is prohibited.",
            )
        if state.pending_evaluation:
            raise GuardrailViolationError(
                "PENDING_EVALUATION",
                f"Tier {tier_id!r} reached checkpoint {state.reached_checkpoint_index} "
                f"(n={state.n_sampled}) which has not been evaluated yet; "
                "cannot skip checkpoint evaluation before sampling further.",
            )
        next_idx = state.next_checkpoint_index
        if next_idx is None:
            raise GuardrailViolationError(
                "CHECKPOINTS_EXHAUSTED",
                f"Tier {tier_id!r} has exhausted all {state.config.num_checkpoints} checkpoints.",
            )

        target_n = state.config.checkpoints[next_idx]
        prev_n = state.n_sampled
        batch_ids = self._ordered_item_ids[prev_n:target_n]
        new_a_calls = sum(
            1 for item_id in batch_ids if item_id not in self._cached_baseline_a
        )
        cached_a_hits = len(batch_ids) - new_a_calls
        new_b_calls = len(batch_ids)
        total_new_calls = new_a_calls + new_b_calls

        if not self._budget.can_spend(total_new_calls):
            raise BudgetExceededError(
                f"Sampling tier {tier_id!r} to checkpoint {next_idx} (n={target_n}) "
                f"requires {total_new_calls} new API call(s) "
                f"({new_a_calls} A + {new_b_calls} B, {cached_a_hits} A cache hit(s)), "
                f"which exceeds remaining budget {self._budget.remaining}."
            )

        # Atomic state commit after all guardrail checks succeed.
        self._budget.spend(total_new_calls)
        if cached_a_hits > 0:
            self._budget.record_cache_hit(cached_a_hits)
        self._cached_baseline_a.update(batch_ids)

        tier_recs = self._tier_records[tier_id]
        newly_sampled_recs = tier_recs[prev_n:target_n]
        new_regressions = sum(1 for rec in newly_sampled_recs if rec.is_regression)

        state.n_sampled = target_n
        state.k_observed += new_regressions
        state.reached_checkpoint_index = next_idx
        state.new_a_calls += new_a_calls
        state.cached_a_hits += cached_a_hits
        state.b_calls += new_b_calls
        self._baseline_a_calls += new_a_calls
        self._degraded_b_calls += new_b_calls

        self._record_event(
            "sample_next_checkpoint",
            tier_id=tier_id,
            details={
                "checkpoint_index": next_idx,
                "n_sampled": target_n,
                "newly_sampled": target_n - prev_n,
                "k_observed": state.k_observed,
                "new_a_calls": new_a_calls,
                "cached_a_hits": cached_a_hits,
                "new_b_calls": new_b_calls,
                "total_new_calls": total_new_calls,
            },
        )

        return {
            "tier_id": tier_id,
            "checkpoint_index": next_idx,
            "n_sampled": target_n,
            "newly_sampled": target_n - prev_n,
            "k_observed": state.k_observed,
            "observed_regression_rate": state.k_observed / target_n,
            "new_a_calls": new_a_calls,
            "cached_a_hits": cached_a_hits,
            "new_b_calls": new_b_calls,
            "total_new_calls": total_new_calls,
            "budget_used": self._budget.used,
            "budget_remaining": self._budget.remaining,
            "requires_evaluation": True,
        }

    # ------------------------------------------------------------------
    # Tool 4: evaluate_checkpoint
    # ------------------------------------------------------------------
    def evaluate_checkpoint(self, tier_id: str) -> dict[str, Any]:
        """Evaluate the currently reached checkpoint for ``tier_id`` via the alpha ledger.

        Uses the unified :meth:`TierAlphaLedger.evaluate_checkpoint` entry point
        so the statistical test and alpha expenditure are guaranteed identical.
        Rejects evaluating before sampling, re-evaluating an already-evaluated
        checkpoint, or re-evaluating a decided tier.
        """
        self._require_not_finalized()
        state = self._get_tier_state(tier_id)

        if state.is_decided:
            raise GuardrailViolationError(
                "TIER_ALREADY_DECIDED",
                f"Tier {tier_id!r} already reached terminal decision {state.decision!r}; "
                "duplicate evaluation is prohibited.",
            )
        if state.reached_checkpoint_index is None:
            raise GuardrailViolationError(
                "CHECKPOINT_NOT_SAMPLED",
                f"Tier {tier_id!r} has not sampled any checkpoint yet; "
                "call sample_next_checkpoint before evaluate_checkpoint.",
            )
        if not state.pending_evaluation:
            raise GuardrailViolationError(
                "DUPLICATE_EVALUATION",
                f"Checkpoint {state.reached_checkpoint_index} for tier {tier_id!r} "
                "has already been evaluated; sample the next checkpoint before evaluating again.",
            )

        cp_idx = state.reached_checkpoint_index
        res, spend_record = self._ledger.evaluate_checkpoint(
            tier_id=tier_id,
            config=state.config,
            n=state.n_sampled,
            k=state.k_observed,
            checkpoint_index=cp_idx,
        )

        metrics = compute_paired_metrics(self._tier_records[tier_id][: state.n_sampled])
        state.evaluated_checkpoint_index = cp_idx
        state.decision = str(res.decision)
        if res.decision is not Decision.CONTINUE:
            state.stopped_reason = (
                "final_checkpoint" if res.is_final_checkpoint else "early_stop"
            )

        cp_entry: dict[str, Any] = {
            "checkpoint_index": res.checkpoint_index,
            "n": res.n,
            "k": res.k,
            "sample_regression_rate": res.k / res.n,
            "p_value_pass": res.p_value_pass,
            "p_value_fail": res.p_value_fail,
            "alpha_used": res.alpha_used,
            "alpha_spent_in_ledger": spend_record.alpha_spent,
            "alpha_threshold": res.alpha_threshold,
            "cumulative_tier_alpha_used": res.cumulative_alpha_used,
            "decision": str(res.decision),
            "is_final_checkpoint": res.is_final_checkpoint,
        }
        state.trajectory.append(cp_entry)

        self._record_event(
            "evaluate_checkpoint",
            tier_id=tier_id,
            details={
                "checkpoint_index": cp_idx,
                "n": res.n,
                "k": res.k,
                "decision": str(res.decision),
                "p_value_pass": res.p_value_pass,
                "p_value_fail": res.p_value_fail,
                "alpha_spent": spend_record.alpha_spent,
            },
        )

        return {
            "tier_id": tier_id,
            **cp_entry,
            "global_alpha_spent": self._ledger.total_spent,
            "global_alpha_remaining": self._ledger.remaining_global_alpha,
            "transition_matrix": metrics["transition_matrix"],
            "accuracy_a": metrics["accuracy_a"],
            "accuracy_b": metrics["accuracy_b"],
            "regression_rate": metrics["regression_rate"],
            "recovery_rate": metrics["recovery_rate"],
        }

    # ------------------------------------------------------------------
    # Tool 5: inspect_regressions
    # ------------------------------------------------------------------
    def inspect_regressions(self, tier_id: str, limit: int = 5) -> dict[str, Any]:
        """Inspect observed ``A=1 -> B=0`` regression items among **already-sampled** records only.

        Strictly refuses inspection if no items have been sampled for ``tier_id``
        and never accesses any item beyond ``[:n_sampled]``.
        """
        state = self._get_tier_state(tier_id)
        lim = _require_int("limit", limit)
        if lim < 1 or lim > MAX_INSPECT_REGRESSIONS_LIMIT:
            raise GuardrailViolationError(
                "INVALID_INSPECT_LIMIT",
                f"limit must lie in [1, {MAX_INSPECT_REGRESSIONS_LIMIT}], got {lim}.",
            )
        if state.n_sampled == 0:
            raise GuardrailViolationError(
                "NO_SAMPLED_ITEMS",
                f"Cannot inspect regressions for tier {tier_id!r} before any items "
                "have been sampled; peeking at unsampled records is prohibited.",
            )

        sampled_slice = self._tier_records[tier_id][: state.n_sampled]
        regressions: list[dict[str, Any]] = []
        total_regressions = 0
        for pos, rec in enumerate(sampled_slice):
            if rec.is_regression:
                total_regressions += 1
                if len(regressions) < lim:
                    regressions.append(
                        {
                            "sample_position": pos,
                            "item_id": rec.item_id,
                            "tier": rec.tier,
                            "a_correct": rec.a_correct,
                            "b_correct": rec.b_correct,
                            "transition": rec.transition,
                        }
                    )

        self._record_event(
            "inspect_regressions",
            tier_id=tier_id,
            details={
                "n_sampled": state.n_sampled,
                "limit": lim,
                "total_regressions_in_sampled": total_regressions,
                "returned_count": len(regressions),
            },
        )

        return {
            "tier_id": tier_id,
            "n_sampled": state.n_sampled,
            "total_regressions_in_sampled": total_regressions,
            "limit": lim,
            "returned_count": len(regressions),
            "regressions": regressions,
            "note": (
                "Inspected strictly within already-sampled prefix [:n_sampled]; "
                "unsampled items remain sealed."
            ),
        }

    # ------------------------------------------------------------------
    # Tool 6: finalize_audit
    # ------------------------------------------------------------------
    def finalize_audit(self, summary_notes: str = "") -> dict[str, Any]:
        """Finalize the audit session and emit the immutable structured report.

        Permitted only when:
            1. No tier has a sampled checkpoint awaiting evaluation, AND
            2. Either all tiers have terminal decisions, OR remaining budget
               cannot cover the next checkpoint of any undecided tier, OR
               :meth:`run_health_check` flagged an ``"UNHEALTHY"`` environment.

        Agent ``summary_notes`` are stored separately and can never modify
        engine-certified ``PASS / FAIL / INCONCLUSIVE`` verdicts.
        """
        self._require_not_finalized()
        if not isinstance(summary_notes, str):
            raise TypeError(
                f"summary_notes must be a str, got {type(summary_notes).__name__}."
            )
        safe_summary_notes = redact_sensitive_text(
            summary_notes,
            extra_secrets=runtime_env_secrets(),
        )

        can_fin, block_reason = self._check_can_finalize()
        if not can_fin:
            raise GuardrailViolationError(
                "PREMATURE_FINALIZE",
                block_reason or "Cannot finalize audit session yet.",
            )

        unhealthy_abort = self._is_unhealthy()

        tiers_report: dict[str, Any] = {}
        per_tier_calls: dict[str, dict[str, int]] = {}
        recommended_safe_tier: str | None = None

        for tid in self._tier_order:
            st = self._tiers[tid]
            if not st.is_decided:
                st.decision = str(Decision.INCONCLUSIVE)
                if unhealthy_abort:
                    st.stopped_reason = "aborted_unhealthy_environment"
                elif st.n_sampled == 0:
                    st.stopped_reason = "budget_exhausted_unvisited"
                else:
                    st.stopped_reason = "budget_exhausted"

            if st.decision == str(Decision.PASS):
                recommended_safe_tier = tid

            if st.n_sampled > 0:
                metrics = compute_paired_metrics(self._tier_records[tid][: st.n_sampled])
                tm = metrics["transition_matrix"]
                acc_a: float | None = metrics["accuracy_a"]
                acc_b: float | None = metrics["accuracy_b"]
                reg_rate: float | None = metrics["regression_rate"]
                rec_rate: float | None = metrics["recovery_rate"]
            else:
                tm = {
                    "a1_b1_both_correct": 0,
                    "a1_b0_regression": 0,
                    "a0_b1_recovery": 0,
                    "a0_b0_both_wrong": 0,
                }
                acc_a = None
                acc_b = None
                reg_rate = None
                rec_rate = None

            tiers_report[tid] = {
                "decision": st.decision,
                "stopped_reason": st.stopped_reason,
                "n_sampled": st.n_sampled,
                "k_observed": st.k_observed,
                "reached_checkpoint_index": st.reached_checkpoint_index,
                "evaluated_checkpoint_index": st.evaluated_checkpoint_index,
                "checkpoints": list(st.config.checkpoints),
                "alpha_allocations": list(st.config.alpha_allocations),
                "transition_matrix": tm,
                "accuracy_a": acc_a,
                "accuracy_b": acc_b,
                "regression_rate": reg_rate,
                "recovery_rate": rec_rate,
                "checkpoints_trajectory": copy.deepcopy(st.trajectory),
            }
            per_tier_calls[tid] = {
                "new_a_calls": st.new_a_calls,
                "cached_a_hits": st.cached_a_hits,
                "b_calls": st.b_calls,
                "total_new_calls": st.new_a_calls + st.b_calls,
            }

        self._record_event(
            "finalize_audit",
            details={
                "decisions": {tid: tiers_report[tid]["decision"] for tid in self._tier_order},
                "recommended_most_aggressive_safe_tier": recommended_safe_tier,
            },
        )

        report: dict[str, Any] = {
            "finalized": True,
            "session_metadata": {
                "data_source": self._data_source,
                "seed": self._seed,
                "population_size": self._population_size,
                "tolerance": self._tolerance,
                "k_accept_max": self._k_accept_max,
                "global_alpha": self._ledger.global_alpha,
                "health_check_sample_size": self._health_check_sample_size,
                "tier_order": list(self._tier_order),
                "shared_permutation_rationale": SHARED_PERMUTATION_RATIONALE,
                "stopping_bias_note": STOPPING_BIAS_NOTE,
                "replay_scope_note": REPLAY_SCOPE_NOTE,
            },
            "health_check": copy.deepcopy(self._health_check_result),
            "tiers": tiers_report,
            "recommended_most_aggressive_safe_tier": recommended_safe_tier,
            "call_accounting": {
                "budget_limit": self._budget.limit,
                "budget_used": self._budget.used,
                "budget_remaining": self._budget.remaining,
                "cache_hits": self._budget.cache_hits,
                "baseline_a_cached_count": len(self._cached_baseline_a),
                "baseline_a_calls": self._baseline_a_calls,
                "degraded_b_calls": self._degraded_b_calls,
                "health_check_calls": self._health_check_calls,
                "per_tier_calls": per_tier_calls,
            },
            "alpha_ledger": {
                "global_alpha": self._ledger.global_alpha,
                "total_allocated": self._ledger.total_allocated,
                "total_spent": self._ledger.total_spent,
                "remaining_global_alpha": self._ledger.remaining_global_alpha,
                "per_tier": {
                    tid: {
                        "allocated": self._ledger.tier_allocated(tid),
                        "spent": self._ledger.tier_spent(tid),
                        "remaining": self._ledger.tier_remaining(tid),
                    }
                    for tid in self._tier_order
                },
                "spend_history": [
                    {
                        "tier_id": rec.tier_id,
                        "checkpoint_index": rec.checkpoint_index,
                        "alpha_spent": rec.alpha_spent,
                    }
                    for rec in self._ledger.history
                ],
            },
            "trajectory": copy.deepcopy(self._trajectory),
            "agent_summary_notes": safe_summary_notes,
        }

        self._finalized = True
        self._final_report = report
        return copy.deepcopy(report)

    # ------------------------------------------------------------------
    # Offline benchmark scoring helper (NOT exposed to agent tools)
    # ------------------------------------------------------------------
    def offline_population_truth(self) -> dict[str, dict[str, Any]]:
        """Compute full frozen population truth per tier for offline benchmark scoring.

        This method is strictly for offline experiment evaluation and unit tests;
        it is never exposed as an agent tool.
        """
        truth: dict[str, dict[str, Any]] = {}
        for tid in self._tier_order:
            recs = self._tier_records[tid]
            metrics = compute_paired_metrics(recs)
            true_k = int(metrics["transition_matrix"]["a1_b0_regression"])
            truth[tid] = {
                "population_size": self._population_size,
                "true_regressions_K": true_k,
                "k_accept_max": self._k_accept_max,
                "is_acceptable": true_k <= self._k_accept_max,
                "true_regression_rate": metrics["regression_rate"],
                "true_recovery_rate": metrics["recovery_rate"],
                "true_accuracy_a": metrics["accuracy_a"],
                "true_accuracy_b": metrics["accuracy_b"],
                "transition_matrix": metrics["transition_matrix"],
            }
        return truth
