"""Group sequential finite-population exact tests and multi-tier alpha ledgers.

This module implements:
    - :class:`AuditConfig`: Immutable, validated configuration for a single-tier
      group sequential hypergeometric audit.
    - :func:`evaluate_checkpoint`: Two-sided exact hypergeometric boundary test
      producing ``PASS``, ``FAIL``, ``CONTINUE``, or ``INCONCLUSIVE``.
    - :class:`TierAlphaLedger`: Pre-specified global alpha-spending ledger across
      multiple degradation tiers and checkpoints with strict anti-overspend
      enforcement.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from fractions import Fraction

import numpy as np

from visprobe.stats.hypergeom import (
    hypergeom_cdf,
    hypergeom_cdf_exact,
    hypergeom_upper_tail,
    hypergeom_upper_tail_exact,
)

_EXACT_COMPARE_REL_TOL: float = 1e-7
_EXACT_COMPARE_ABS_TOL: float = 1e-12


class AlphaBudgetExceededError(ValueError):
    """Raised when an alpha allocation or spend would exceed its pre-set budget."""


class Decision(StrEnum):
    """Terminal or intermediate statistical audit decision at a checkpoint."""

    PASS = "PASS"
    FAIL = "FAIL"
    CONTINUE = "CONTINUE"
    INCONCLUSIVE = "INCONCLUSIVE"


def _require_int(name: str, value: int | np.integer) -> int:
    """Validate that ``value`` is an integer (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    return int(value)


def _require_finite_float(name: str, value: float | int | np.floating | np.integer) -> float:
    """Validate that ``value`` is a finite real number (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return numeric


def _to_exact_rational(value: float) -> Fraction:
    """Convert a validated finite float to its exact decimal rational value.

    Uses ``Fraction(str(value))`` so base-10 inputs (e.g. ``0.1``, ``0.2``,
    ``0.3``, ``0.05``, ``1e-14``) preserve exact decimal arithmetic without
    binary IEEE-754 drift or dependence on the global ``decimal`` context.
    """
    return Fraction(str(value))


def _is_near_threshold(p_approx: float, threshold: float) -> bool:
    """Return whether a floating-point tail probability is close to ``threshold``."""
    return math.isclose(
        p_approx,
        threshold,
        rel_tol=_EXACT_COMPARE_REL_TOL,
        abs_tol=_EXACT_COMPARE_ABS_TOL,
    )


def compute_k_accept_max(population_size: int, tolerance: float) -> int:
    """Compute ``K_accept_max = floor(tolerance * N)`` via exact integer arithmetic.

    Converts ``tolerance`` to an exact reduced integer ratio from its decimal
    representation and evaluates ``(population_size * num) // den``, avoiding
    both binary IEEE-754 underflow (e.g. ``0.29 * 100``) and any dependence on
    external ``decimal`` context precision.

    Args:
        population_size: Finite population size ``N >= 1``.
        tolerance: Maximum acceptable regression rate in ``[0.0, 1.0)``.

    Returns:
        Integer threshold ``K_accept_max`` satisfying ``0 <= K_accept_max < N``.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If ``population_size < 1`` or ``tolerance`` is outside ``[0.0, 1.0)``.
    """
    pop = _require_int("population_size", population_size)
    tol = _require_finite_float("tolerance", tolerance)
    if pop < 1:
        raise ValueError(f"population_size must be >= 1, got {pop}.")
    if tol < 0.0 or tol >= 1.0:
        raise ValueError(f"tolerance must lie in [0.0, 1.0), got {tol}.")

    tol_ratio = _to_exact_rational(tol)
    k_accept = (pop * tol_ratio.numerator) // tol_ratio.denominator
    if k_accept >= pop:
        raise ValueError(
            f"tolerance {tol} yields K_accept_max={k_accept} >= population_size={pop}; "
            "at least one unacceptable population state must exist."
        )
    return k_accept


@dataclass(frozen=True)
class AuditConfig:
    """Validated, immutable configuration for a finite-population sequential audit.

    Attributes:
        population_size: Finite population size ``N >= 1``.
        checkpoints: Strictly increasing sample sizes ``0 < n_0 < ... < n_{J-1} <= N``.
        alpha_allocations: Strictly positive two-sided alpha budgets ``alpha_j`` per
            checkpoint (each split evenly into ``alpha_j / 2`` for PASS and FAIL),
            whose sum must not exceed ``alpha_budget``.
        tolerance: Maximum acceptable population regression rate in ``[0.0, 1.0)``.
            Defaults to ``0.05``.
        alpha_budget: Parameterized upper bound on total allocated alpha in
            ``(0.0, 1.0)``. Defaults to ``0.05``.
    """

    population_size: int
    checkpoints: Sequence[int]
    alpha_allocations: Sequence[float]
    tolerance: float = 0.05
    alpha_budget: float = 0.05
    _k_accept_max: int = field(init=False, repr=False, compare=False)
    _exact_alpha_allocations: tuple[Fraction, ...] = field(init=False, repr=False, compare=False)
    _exact_alpha_budget: Fraction = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        pop = _require_int("population_size", self.population_size)
        if pop < 1:
            raise ValueError(f"population_size must be >= 1, got {pop}.")

        tol = _require_finite_float("tolerance", self.tolerance)
        if tol < 0.0 or tol >= 1.0:
            raise ValueError(f"tolerance must lie in [0.0, 1.0), got {tol}.")

        budget = _require_finite_float("alpha_budget", self.alpha_budget)
        if budget <= 0.0 or budget >= 1.0:
            raise ValueError(f"alpha_budget must lie in (0.0, 1.0), got {budget}.")

        if isinstance(self.checkpoints, (str, bytes)) or not isinstance(self.checkpoints, Sequence):
            raise TypeError("checkpoints must be a sequence of integers.")
        if len(self.checkpoints) == 0:
            raise ValueError("checkpoints must be non-empty.")

        norm_checkpoints = tuple(_require_int("checkpoint", cp) for cp in self.checkpoints)
        prev = 0
        for idx, cp in enumerate(norm_checkpoints):
            if cp <= 0:
                raise ValueError(f"checkpoints[{idx}] must be >= 1, got {cp}.")
            if cp > pop:
                raise ValueError(
                    f"checkpoints[{idx}] ({cp}) exceeds population_size ({pop})."
                )
            if cp <= prev:
                raise ValueError(
                    f"checkpoints must be strictly increasing, but checkpoints[{idx}]={cp} "
                    f"<= previous {prev}."
                )
            prev = cp

        if isinstance(self.alpha_allocations, (str, bytes)) or not isinstance(
            self.alpha_allocations, Sequence
        ):
            raise TypeError("alpha_allocations must be a sequence of real numbers.")
        if len(self.alpha_allocations) != len(norm_checkpoints):
            raise ValueError(
                f"alpha_allocations length ({len(self.alpha_allocations)}) must match "
                f"checkpoints length ({len(norm_checkpoints)})."
            )

        norm_alphas = tuple(
            _require_finite_float(f"alpha_allocations[{idx}]", a)
            for idx, a in enumerate(self.alpha_allocations)
        )
        for idx, alpha_j in enumerate(norm_alphas):
            if alpha_j <= 0.0:
                raise ValueError(f"alpha_allocations[{idx}] must be > 0, got {alpha_j}.")
            if alpha_j >= 1.0:
                raise ValueError(f"alpha_allocations[{idx}] must be < 1, got {alpha_j}.")

        exact_budget = _to_exact_rational(budget)
        exact_alphas = tuple(_to_exact_rational(a) for a in norm_alphas)
        exact_total = sum(exact_alphas, Fraction(0))
        if exact_total > exact_budget:
            raise AlphaBudgetExceededError(
                f"Sum of alpha_allocations ({float(exact_total):.17g}) exceeds "
                f"alpha_budget ({budget:.17g})."
            )

        # Freeze K_accept_max at initialization so thresholds never drift.
        k_accept = compute_k_accept_max(pop, tol)

        object.__setattr__(self, "population_size", pop)
        object.__setattr__(self, "checkpoints", norm_checkpoints)
        object.__setattr__(self, "alpha_allocations", norm_alphas)
        object.__setattr__(self, "tolerance", tol)
        object.__setattr__(self, "alpha_budget", budget)
        object.__setattr__(self, "_k_accept_max", k_accept)
        object.__setattr__(self, "_exact_alpha_allocations", exact_alphas)
        object.__setattr__(self, "_exact_alpha_budget", exact_budget)

    @property
    def k_accept_max(self) -> int:
        """Maximum acceptable population regression count ``floor(tolerance * N)``."""
        return self._k_accept_max

    @property
    def k_reject_min(self) -> int:
        """Minimum unacceptable population regression count ``k_accept_max + 1``."""
        return self._k_accept_max + 1

    @property
    def num_checkpoints(self) -> int:
        """Total number of pre-specified checkpoints."""
        return len(self.checkpoints)

    @property
    def total_alpha(self) -> float:
        """Total alpha allocated across all checkpoints."""
        return float(sum(self._exact_alpha_allocations, Fraction(0)))


@dataclass(frozen=True)
class CheckpointResult:
    """Structured result of evaluating a single pre-specified checkpoint.

    Attributes:
        checkpoint_index: Zero-based index into ``config.checkpoints``.
        n: Sample size evaluated at this checkpoint.
        k: Observed number of regressions among the ``n`` sampled items.
        k_accept_max: Acceptable population threshold ``floor(tolerance * N)``.
        p_value_pass: Exact lower-tail p-value ``P(X <= k | K = k_accept_max + 1)``.
        p_value_fail: Exact upper-tail p-value ``P(X >= k | K = k_accept_max)``.
        decision: Resulting ``PASS``, ``FAIL``, ``CONTINUE``, or ``INCONCLUSIVE``.
        alpha_used: Two-sided alpha budget ``alpha_j`` allocated to this checkpoint.
        alpha_threshold: One-sided significance threshold ``alpha_j / 2``.
        cumulative_alpha_used: Cumulative alpha spent through ``checkpoint_index``.
        is_final_checkpoint: Whether this checkpoint is the last in ``config``.
    """

    checkpoint_index: int
    n: int
    k: int
    k_accept_max: int
    p_value_pass: float
    p_value_fail: float
    decision: Decision
    alpha_used: float
    alpha_threshold: float
    cumulative_alpha_used: float
    is_final_checkpoint: bool


def evaluate_checkpoint(
    config: AuditConfig,
    n: int,
    k: int,
    checkpoint_index: int,
) -> CheckpointResult:
    """Evaluate a pre-specified checkpoint using exact hypergeometric boundary tests.

    Tests the acceptable region ``K <= K_accept_max`` against the unacceptable
    region ``K >= K_accept_max + 1`` at boundary counts using a symmetric
    two-sided split ``alpha_j / 2``:
        - ``PASS`` if ``p_value_pass = P_{K=K_accept_max+1}(X <= k) <= alpha_j / 2``
        - ``FAIL`` if ``p_value_fail = P_{K=K_accept_max}(X >= k) <= alpha_j / 2``
        - ``INCONCLUSIVE`` if neither holds at the final checkpoint
        - ``CONTINUE`` otherwise.

    Because coupling guarantees ``p_value_pass + p_value_fail >= 1`` and
    ``alpha_j < 1``, ``PASS`` and ``FAIL`` are strictly mutually exclusive.
    Whenever a floating-point tail probability is close to ``alpha_j / 2``, the
    final comparison is resolved using exact integer combinatorics and rational
    arithmetic so boundary ties and near-ties are never misclassified.

    Args:
        config: Validated :class:`AuditConfig` for the audit.
        n: Sample size observed; must equal ``config.checkpoints[checkpoint_index]``.
        k: Observed regression count in the sample (``0 <= k <= n``).
        checkpoint_index: Zero-based checkpoint index.

    Returns:
        Structured :class:`CheckpointResult`.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If ``checkpoint_index``, ``n``, or ``k`` violates guardrails.
    """
    if not isinstance(config, AuditConfig):
        raise TypeError(f"config must be an AuditConfig, got {type(config).__name__}.")

    idx = _require_int("checkpoint_index", checkpoint_index)
    if idx < 0 or idx >= config.num_checkpoints:
        raise ValueError(
            f"checkpoint_index must be in [0, {config.num_checkpoints - 1}], got {idx}."
        )

    sample_n = _require_int("n", n)
    expected_n = config.checkpoints[idx]
    if sample_n != expected_n:
        raise ValueError(
            f"Sample size n={sample_n} does not match pre-specified "
            f"checkpoints[{idx}]={expected_n}."
        )

    obs_k = _require_int("k", k)
    if obs_k < 0 or obs_k > sample_n:
        raise ValueError(f"Observed count k must satisfy 0 <= k <= n ({sample_n}), got {obs_k}.")

    pop = config.population_size
    k_accept = config.k_accept_max
    alpha_j = config.alpha_allocations[idx]
    alpha_half_exact = config._exact_alpha_allocations[idx] / 2
    alpha_half = float(alpha_half_exact)
    is_final = idx == config.num_checkpoints - 1

    p_value_pass = hypergeom_cdf(obs_k, pop, k_accept + 1, sample_n)
    p_value_fail = hypergeom_upper_tail(obs_k, pop, k_accept, sample_n)

    if _is_near_threshold(p_value_pass, alpha_half):
        exact_pass = hypergeom_cdf_exact(obs_k, pop, k_accept + 1, sample_n)
        p_value_pass = float(exact_pass)
        pass_rejected = exact_pass <= alpha_half_exact
    else:
        pass_rejected = p_value_pass <= alpha_half

    if _is_near_threshold(p_value_fail, alpha_half):
        exact_fail = hypergeom_upper_tail_exact(obs_k, pop, k_accept, sample_n)
        p_value_fail = float(exact_fail)
        fail_rejected = exact_fail <= alpha_half_exact
    else:
        fail_rejected = p_value_fail <= alpha_half

    if pass_rejected:
        decision = Decision.PASS
    elif fail_rejected:
        decision = Decision.FAIL
    elif is_final:
        decision = Decision.INCONCLUSIVE
    else:
        decision = Decision.CONTINUE

    cum_alpha = float(sum(config._exact_alpha_allocations[: idx + 1], Fraction(0)))

    return CheckpointResult(
        checkpoint_index=idx,
        n=sample_n,
        k=obs_k,
        k_accept_max=k_accept,
        p_value_pass=p_value_pass,
        p_value_fail=p_value_fail,
        decision=decision,
        alpha_used=alpha_j,
        alpha_threshold=alpha_half,
        cumulative_alpha_used=cum_alpha,
        is_final_checkpoint=is_final,
    )


@dataclass(frozen=True)
class AlphaSpendRecord:
    """Immutable audit log entry for a single checkpoint alpha spend."""

    tier_id: str
    checkpoint_index: int
    alpha_spent: float


class TierAlphaLedger:
    """Pre-allocated, non-overspendable global alpha ledger across multiple tiers.

    All per-tier, per-checkpoint alpha allocations ``alpha_{m, j}`` are frozen at
    construction time and validated against ``global_alpha``. By the union bound,
    recording every evaluated checkpoint in this ledger ensures the family-wise
    decision error across arbitrary adaptive multi-tier exploration never exceeds
    ``global_alpha``.
    """

    def __init__(
        self,
        tier_allocations: Mapping[str, Sequence[float]],
        global_alpha: float = 0.05,
    ) -> None:
        """Initialize and freeze the multi-tier alpha allocation schedule.

        Args:
            tier_allocations: Mapping from ``tier_id`` to a non-empty sequence of
                strictly positive checkpoint alpha allocations.
            global_alpha: Parameterized global family-wise error bound in
                ``(0.0, 1.0)``. Defaults to ``0.05``.

        Raises:
            TypeError: If ``tier_allocations`` or its entries have invalid types.
            ValueError: If ``global_alpha`` is invalid or any tier schedule is empty
                or contains non-positive values.
            AlphaBudgetExceededError: If total allocated alpha exceeds ``global_alpha``.
        """
        g_alpha = _require_finite_float("global_alpha", global_alpha)
        if g_alpha <= 0.0 or g_alpha >= 1.0:
            raise ValueError(f"global_alpha must lie in (0.0, 1.0), got {g_alpha}.")
        exact_global_alpha = _to_exact_rational(g_alpha)

        if not isinstance(tier_allocations, Mapping) or len(tier_allocations) == 0:
            raise ValueError("tier_allocations must be a non-empty mapping.")

        frozen_allocs: dict[str, tuple[float, ...]] = {}
        frozen_exact_allocs: dict[str, tuple[Fraction, ...]] = {}
        all_exact_values: list[Fraction] = []
        for tier_id, schedule in tier_allocations.items():
            if not isinstance(tier_id, str) or not tier_id.strip():
                raise ValueError(f"tier_id must be a non-empty string, got {tier_id!r}.")
            if isinstance(schedule, (str, bytes)) or not isinstance(schedule, Sequence):
                raise TypeError(f"Allocations for tier {tier_id!r} must be a sequence of floats.")
            if len(schedule) == 0:
                raise ValueError(f"Allocations for tier {tier_id!r} must be non-empty.")

            norm_schedule: list[float] = []
            exact_schedule: list[Fraction] = []
            for idx, val in enumerate(schedule):
                alpha_mj = _require_finite_float(f"{tier_id}[{idx}]", val)
                if alpha_mj <= 0.0 or alpha_mj >= 1.0:
                    raise ValueError(
                        f"Allocation {tier_id}[{idx}] must lie in (0.0, 1.0), got {alpha_mj}."
                    )
                exact_mj = _to_exact_rational(alpha_mj)
                norm_schedule.append(alpha_mj)
                exact_schedule.append(exact_mj)
                all_exact_values.append(exact_mj)
            frozen_allocs[tier_id] = tuple(norm_schedule)
            frozen_exact_allocs[tier_id] = tuple(exact_schedule)

        exact_total_alloc = sum(all_exact_values, Fraction(0))
        if exact_total_alloc > exact_global_alpha:
            raise AlphaBudgetExceededError(
                f"Total pre-allocated alpha ({float(exact_total_alloc):.17g}) exceeds "
                f"global_alpha ({g_alpha:.17g})."
            )

        self._global_alpha: float = g_alpha
        self._exact_global_alpha: Fraction = exact_global_alpha
        self._allocations: dict[str, tuple[float, ...]] = frozen_allocs
        self._exact_allocations: dict[str, tuple[Fraction, ...]] = frozen_exact_allocs
        self._exact_tier_allocated: dict[str, Fraction] = {
            tid: sum(sched, Fraction(0)) for tid, sched in frozen_exact_allocs.items()
        }
        self._exact_total_allocated: Fraction = exact_total_alloc
        self._spent_cells: dict[tuple[str, int], Fraction] = {}
        self._exact_tier_spent: dict[str, Fraction] = {tid: Fraction(0) for tid in frozen_allocs}
        self._exact_total_spent: Fraction = Fraction(0)
        self._history: list[AlphaSpendRecord] = []

    @classmethod
    def from_configs(
        cls,
        configs: Mapping[str, AuditConfig],
        global_alpha: float = 0.05,
    ) -> TierAlphaLedger:
        """Construct a :class:`TierAlphaLedger` from per-tier :class:`AuditConfig` objects.

        Args:
            configs: Mapping from ``tier_id`` to :class:`AuditConfig`.
            global_alpha: Global alpha budget in ``(0.0, 1.0)``.

        Returns:
            Initialized :class:`TierAlphaLedger`.
        """
        if not isinstance(configs, Mapping) or len(configs) == 0:
            raise ValueError("configs must be a non-empty mapping.")
        tier_allocs: dict[str, tuple[float, ...]] = {}
        for tier_id, cfg in configs.items():
            if not isinstance(cfg, AuditConfig):
                raise TypeError(
                    f"Config for tier {tier_id!r} must be an AuditConfig, got {type(cfg).__name__}."
                )
            tier_allocs[tier_id] = tuple(cfg.alpha_allocations)
        return cls(tier_allocations=tier_allocs, global_alpha=global_alpha)

    @property
    def global_alpha(self) -> float:
        """Global family-wise alpha ceiling."""
        return self._global_alpha

    @property
    def tiers(self) -> tuple[str, ...]:
        """Tuple of registered tier identifiers."""
        return tuple(self._allocations.keys())

    @property
    def total_allocated(self) -> float:
        """Sum of all pre-allocated checkpoint alpha values across all tiers."""
        return float(self._exact_total_allocated)

    @property
    def total_spent(self) -> float:
        """Total alpha recorded as spent so far across all tiers."""
        return float(self._exact_total_spent)

    @property
    def remaining_global_alpha(self) -> float:
        """Unspent portion of ``global_alpha``."""
        return float(max(Fraction(0), self._exact_global_alpha - self._exact_total_spent))

    @property
    def unallocated_alpha(self) -> float:
        """Portion of ``global_alpha`` not assigned to any tier."""
        return float(max(Fraction(0), self._exact_global_alpha - self._exact_total_allocated))

    @property
    def history(self) -> tuple[AlphaSpendRecord, ...]:
        """Immutable chronological log of all alpha spend records."""
        return tuple(self._history)

    def _get_tier_schedule(self, tier_id: str) -> tuple[float, ...]:
        if tier_id not in self._allocations:
            raise KeyError(f"Unknown tier_id: {tier_id!r}.")
        return self._allocations[tier_id]

    def tier_allocations(self, tier_id: str) -> tuple[float, ...]:
        """Return the frozen checkpoint alpha schedule for ``tier_id``."""
        return self._get_tier_schedule(tier_id)

    def checkpoint_allocation(self, tier_id: str, checkpoint_index: int) -> float:
        """Return the pre-allocated alpha for ``(tier_id, checkpoint_index)``."""
        schedule = self._get_tier_schedule(tier_id)
        idx = _require_int("checkpoint_index", checkpoint_index)
        if idx < 0 or idx >= len(schedule):
            raise ValueError(
                f"checkpoint_index for tier {tier_id!r} must be in "
                f"[0, {len(schedule) - 1}], got {idx}."
            )
        return schedule[idx]

    def tier_allocated(self, tier_id: str) -> float:
        """Return the total pre-allocated alpha for ``tier_id``."""
        self._get_tier_schedule(tier_id)
        return float(self._exact_tier_allocated[tier_id])

    def tier_spent(self, tier_id: str) -> float:
        """Return the total alpha spent so far on ``tier_id``."""
        self._get_tier_schedule(tier_id)
        return float(self._exact_tier_spent[tier_id])

    def tier_remaining(self, tier_id: str) -> float:
        """Return the remaining unspent pre-allocated alpha for ``tier_id``."""
        self._get_tier_schedule(tier_id)
        return float(
            max(Fraction(0), self._exact_tier_allocated[tier_id] - self._exact_tier_spent[tier_id])
        )

    def is_spent(self, tier_id: str, checkpoint_index: int) -> bool:
        """Return whether ``(tier_id, checkpoint_index)`` has already been spent."""
        self.checkpoint_allocation(tier_id, checkpoint_index)
        return (tier_id, int(checkpoint_index)) in self._spent_cells

    def spend(
        self,
        tier_id: str,
        checkpoint_index: int,
        amount: float | None = None,
    ) -> AlphaSpendRecord:
        """Record alpha expenditure for a pre-allocated ``(tier_id, checkpoint_index)``.

        Args:
            tier_id: Registered tier identifier.
            checkpoint_index: Zero-based checkpoint index within that tier.
            amount: Optional explicit alpha amount to spend; defaults to the exact
                pre-allocated cell value ``alpha_{tier, checkpoint}``. Cannot exceed
                the pre-allocated cell amount or remaining global budget.

        Returns:
            Immutable :class:`AlphaSpendRecord` appended to :attr:`history`.

        Raises:
            KeyError: If ``tier_id`` is not registered.
            TypeError: If ``checkpoint_index`` or ``amount`` has an invalid type.
            ValueError: If ``checkpoint_index`` is out of range or ``amount <= 0``.
            AlphaBudgetExceededError: If the checkpoint was already spent or the
                requested amount exceeds the cell, tier, or global budget.
        """
        allocated = self.checkpoint_allocation(tier_id, checkpoint_index)
        idx = int(checkpoint_index)
        key = (tier_id, idx)

        if key in self._spent_cells:
            raise AlphaBudgetExceededError(
                f"Alpha for tier {tier_id!r}, checkpoint {idx} has already been spent."
            )

        exact_allocated = self._exact_allocations[tier_id][idx]

        if amount is None:
            spend_val = allocated
            exact_spend = exact_allocated
        else:
            spend_val = _require_finite_float("amount", amount)
            if spend_val <= 0.0:
                raise ValueError(f"amount must be > 0, got {spend_val}.")
            exact_spend = _to_exact_rational(spend_val)

        if exact_spend > exact_allocated:
            raise AlphaBudgetExceededError(
                f"Requested spend ({spend_val:.17g}) for tier {tier_id!r}, checkpoint {idx} "
                f"exceeds pre-allocated cell budget ({allocated:.17g})."
            )

        if self._exact_tier_spent[tier_id] + exact_spend > self._exact_tier_allocated[tier_id]:
            raise AlphaBudgetExceededError(
                f"Requested spend ({spend_val:.17g}) exceeds remaining budget for tier {tier_id!r}."
            )

        if self._exact_total_spent + exact_spend > self._exact_global_alpha:
            raise AlphaBudgetExceededError(
                f"Requested spend ({spend_val:.17g}) exceeds remaining global_alpha "
                f"({self.remaining_global_alpha:.17g})."
            )

        record = AlphaSpendRecord(tier_id=tier_id, checkpoint_index=idx, alpha_spent=spend_val)
        self._spent_cells[key] = exact_spend
        self._exact_tier_spent[tier_id] += exact_spend
        self._exact_total_spent += exact_spend
        self._history.append(record)
        return record

    def build_tier_config(
        self,
        tier_id: str,
        population_size: int,
        checkpoints: Sequence[int],
        tolerance: float = 0.05,
    ) -> AuditConfig:
        """Build an :class:`AuditConfig` bound to this tier's pre-allocated alpha schedule.

        Args:
            tier_id: Registered tier identifier.
            population_size: Finite population size ``N``.
            checkpoints: Checkpoint sample sizes matching the tier's schedule length.
            tolerance: Acceptable regression-rate threshold.

        Returns:
            Validated :class:`AuditConfig` whose ``alpha_budget`` equals the tier's
            pre-allocated share.
        """
        schedule = self._get_tier_schedule(tier_id)
        exact_budget = self._exact_tier_allocated[tier_id]
        budget = float(exact_budget)
        if _to_exact_rational(budget) < exact_budget:
            budget = math.nextafter(budget, math.inf)
        return AuditConfig(
            population_size=population_size,
            checkpoints=checkpoints,
            alpha_allocations=schedule,
            tolerance=tolerance,
            alpha_budget=budget,
        )

    def evaluate_checkpoint(
        self,
        tier_id: str,
        config: AuditConfig,
        n: int,
        k: int,
        checkpoint_index: int,
    ) -> tuple[CheckpointResult, AlphaSpendRecord]:
        """Atomically validate, evaluate, and record alpha spend for a checkpoint.

        This unified entry point enforces that the alpha threshold actually used
        by :func:`evaluate_checkpoint` matches the pre-allocated cell in this
        ledger, prevents duplicate checkpoint evaluation, and guarantees that
        statistical testing and alpha accounting cannot diverge.

        Args:
            tier_id: Registered tier identifier in this ledger.
            config: Tier :class:`AuditConfig` whose ``alpha_allocations`` must
                match this ledger's pre-allocated schedule for ``tier_id``.
            n: Sample size observed (must equal ``config.checkpoints[checkpoint_index]``).
            k: Observed regression count in the sample (``0 <= k <= n``).
            checkpoint_index: Zero-based checkpoint index within ``tier_id``.

        Returns:
            Tuple ``(checkpoint_result, spend_record)`` with identical alpha values.

        Raises:
            KeyError: If ``tier_id`` is not registered in this ledger.
            TypeError: If ``config`` or integer arguments have invalid types.
            ValueError: If ``config`` does not match the ledger's schedule or
                ``n`` / ``k`` / ``checkpoint_index`` is invalid.
            AlphaBudgetExceededError: If the checkpoint was already spent or
                spending would exceed tier or global alpha budgets.
        """
        return evaluate_checkpoint_with_ledger(
            self,
            tier_id=tier_id,
            config=config,
            n=n,
            k=k,
            checkpoint_index=checkpoint_index,
        )


def evaluate_checkpoint_with_ledger(
    ledger: TierAlphaLedger,
    tier_id: str,
    config: AuditConfig,
    n: int,
    k: int,
    checkpoint_index: int,
) -> tuple[CheckpointResult, AlphaSpendRecord]:
    """Unified checkpoint evaluation and alpha-ledger spend entry point.

    Validates that ``config`` and ``ledger`` agree identically (in exact rational
    arithmetic) on the alpha allocation for ``(tier_id, checkpoint_index)``,
    verifies the checkpoint has not yet been spent, computes the exact
    hypergeometric :class:`CheckpointResult`, and atomically records the
    corresponding :class:`AlphaSpendRecord` in ``ledger``.

    Args:
        ledger: Pre-allocated :class:`TierAlphaLedger`.
        tier_id: Registered tier identifier.
        config: Validated :class:`AuditConfig` for ``tier_id``.
        n: Sample size evaluated at ``checkpoint_index``.
        k: Observed regression count in the sample.
        checkpoint_index: Zero-based checkpoint index.

    Returns:
        Tuple ``(result, spend_record)`` where ``result.alpha_used`` equals
        ``spend_record.alpha_spent``.

    Raises:
        TypeError: If ``ledger`` or ``config`` has an invalid type.
        KeyError: If ``tier_id`` is unknown to ``ledger``.
        ValueError: If ``config`` schedule diverges from ``ledger`` or
            checkpoint inputs are invalid.
        AlphaBudgetExceededError: If the checkpoint was already spent or
            would exceed pre-allocated tier/global budgets.
    """
    if not isinstance(ledger, TierAlphaLedger):
        raise TypeError(f"ledger must be a TierAlphaLedger, got {type(ledger).__name__}.")
    if not isinstance(config, AuditConfig):
        raise TypeError(f"config must be an AuditConfig, got {type(config).__name__}.")

    ledger_schedule = ledger.tier_allocations(tier_id)
    if len(config.alpha_allocations) != len(ledger_schedule):
        raise ValueError(
            f"Config for tier {tier_id!r} has {len(config.alpha_allocations)} checkpoint(s), "
            f"which does not match ledger schedule length ({len(ledger_schedule)})."
        )

    idx = _require_int("checkpoint_index", checkpoint_index)
    if idx < 0 or idx >= len(ledger_schedule):
        raise ValueError(
            f"checkpoint_index for tier {tier_id!r} must be in "
            f"[0, {len(ledger_schedule) - 1}], got {idx}."
        )

    if config._exact_alpha_allocations[idx] != ledger._exact_allocations[tier_id][idx]:
        raise ValueError(
            f"Config alpha ({config.alpha_allocations[idx]:.17g}) for tier {tier_id!r}, "
            f"checkpoint {idx} does not match ledger allocation "
            f"({ledger_schedule[idx]:.17g})."
        )

    if ledger.is_spent(tier_id, idx):
        raise AlphaBudgetExceededError(
            f"Alpha for tier {tier_id!r}, checkpoint {idx} has already been spent."
        )

    # Validate & compute exact statistical result BEFORE mutating ledger state.
    result = evaluate_checkpoint(config=config, n=n, k=k, checkpoint_index=idx)
    spend_record = ledger.spend(tier_id=tier_id, checkpoint_index=idx)

    # Defensive consistency invariant between statistical test and ledger spend.
    if _to_exact_rational(result.alpha_used) != _to_exact_rational(spend_record.alpha_spent):
        raise RuntimeError(
            "Internal invariant violation: evaluated alpha differs from ledger spend."
        )

    return result, spend_record
