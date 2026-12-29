"""Exact dynamic programming for finite-population group sequential operating curves.

Computes exact ``PASS``, ``FAIL``, and ``INCONCLUSIVE`` probabilities along with
the exact expected sample size ``E[N_stop]`` for any true population regression
count ``K in {0, ..., N}``, using conditional hypergeometric transitions between
checkpoints and strictly excluding stopped paths from subsequent stages.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from visprobe.stats.hypergeom import hypergeom_pmf_array, hypergeom_pmf_matrix
from visprobe.stats.sequential import AuditConfig, Decision, evaluate_checkpoint


def _require_int(name: str, value: int | np.integer) -> int:
    """Validate that ``value`` is an integer (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    return int(value)


@dataclass(frozen=True)
class _CheckpointMasks:
    """Precomputed decision indicator masks for one checkpoint."""

    pass_mask: NDArray[np.bool_]
    fail_mask: NDArray[np.bool_]
    inconclusive_mask: NDArray[np.bool_]
    continue_mask: NDArray[np.bool_]


def _build_decision_masks(config: AuditConfig) -> tuple[_CheckpointMasks, ...]:
    """Precompute exact decision masks for every ``k in 0..n_j`` via ``evaluate_checkpoint``."""
    masks: list[_CheckpointMasks] = []
    for cp_idx, n_curr in enumerate(config.checkpoints):
        pass_mask = np.zeros(n_curr + 1, dtype=np.bool_)
        fail_mask = np.zeros(n_curr + 1, dtype=np.bool_)
        inc_mask = np.zeros(n_curr + 1, dtype=np.bool_)
        cont_mask = np.zeros(n_curr + 1, dtype=np.bool_)

        for k in range(n_curr + 1):
            decision = evaluate_checkpoint(config, n_curr, k, cp_idx).decision
            if decision is Decision.PASS:
                pass_mask[k] = True
            elif decision is Decision.FAIL:
                fail_mask[k] = True
            elif decision is Decision.INCONCLUSIVE:
                inc_mask[k] = True
            else:
                cont_mask[k] = True

        masks.append(
            _CheckpointMasks(
                pass_mask=pass_mask,
                fail_mask=fail_mask,
                inconclusive_mask=inc_mask,
                continue_mask=cont_mask,
            )
        )
    return tuple(masks)


@dataclass(frozen=True)
class OperatingPoint:
    """Exact operating characteristics for a single true population count ``K``.

    Attributes:
        K: True number of regressions in the finite population.
        population_size: Finite population size ``N``.
        true_rate: True regression rate ``K / N``.
        probability_pass: Exact total probability of deciding ``PASS``.
        probability_fail: Exact total probability of deciding ``FAIL``.
        probability_inconclusive: Exact total probability of ending ``INCONCLUSIVE``.
        expected_n: Exact expected stopping sample size ``E[N_stop]``.
        pass_by_checkpoint: Probability of stopping with ``PASS`` at each checkpoint.
        fail_by_checkpoint: Probability of stopping with ``FAIL`` at each checkpoint.
        stop_by_checkpoint: Total probability of stopping at each checkpoint.
        is_acceptable: ``True`` iff ``K <= config.k_accept_max``.
        p_decision_error: Probability of a wrong decision (``probability_fail`` when
            ``is_acceptable`` is ``True``, otherwise ``probability_pass``).
        p_correct_decision: Probability of a correct decision (``probability_pass`` when
            ``is_acceptable`` is ``True``, otherwise ``probability_fail``).
        decision_rate: Probability of reaching a conclusive decision
            (``probability_pass + probability_fail``).
    """

    K: int
    population_size: int
    true_rate: float
    probability_pass: float
    probability_fail: float
    probability_inconclusive: float
    expected_n: float
    pass_by_checkpoint: tuple[float, ...]
    fail_by_checkpoint: tuple[float, ...]
    stop_by_checkpoint: tuple[float, ...]
    is_acceptable: bool
    p_decision_error: float
    p_correct_decision: float
    decision_rate: float


@dataclass(frozen=True)
class OperatingSweep:
    """Exact operating characteristics across a collection of population counts ``K``."""

    config: AuditConfig
    points: tuple[OperatingPoint, ...]

    def __len__(self) -> int:
        return len(self.points)

    def __iter__(self) -> Iterator[OperatingPoint]:
        return iter(self.points)

    def __getitem__(self, index: int) -> OperatingPoint:
        return self.points[index]

    @property
    def max_decision_error(self) -> float:
        """Maximum wrong-decision probability across all scanned ``K`` values."""
        return max((pt.p_decision_error for pt in self.points), default=0.0)

    @property
    def worst_case_error_K(self) -> int:
        """Population count ``K`` achieving :attr:`max_decision_error`."""
        if not self.points:
            raise ValueError("OperatingSweep contains no points.")
        return max(self.points, key=lambda pt: pt.p_decision_error).K

    @property
    def max_false_fail(self) -> float:
        """Maximum ``probability_fail`` among acceptable states ``K <= K_accept_max``."""
        return max((pt.probability_fail for pt in self.points if pt.is_acceptable), default=0.0)

    @property
    def max_false_pass(self) -> float:
        """Maximum ``probability_pass`` among unacceptable states ``K > K_accept_max``."""
        return max(
            (pt.probability_pass for pt in self.points if not pt.is_acceptable), default=0.0
        )

    def point_for_K(self, K: int) -> OperatingPoint:
        """Retrieve the :class:`OperatingPoint` corresponding to population count ``K``."""
        target = _require_int("K", K)
        if 0 <= target < len(self.points) and self.points[target].K == target:
            return self.points[target]
        for pt in self.points:
            if pt.K == target:
                return pt
        raise KeyError(f"K={target} is not present in this OperatingSweep.")


def _compute_operating_point_with_masks(
    config: AuditConfig,
    K: int,
    masks: tuple[_CheckpointMasks, ...],
) -> OperatingPoint:
    """Run exact conditional-hypergeometric DP for one ``K`` with precomputed masks."""
    pop = config.population_size
    checkpoints = config.checkpoints

    p_pass_total = 0.0
    p_fail_total = 0.0
    p_inc_total = 0.0
    expected_n = 0.0
    pass_by_cp: list[float] = []
    fail_by_cp: list[float] = []
    stop_by_cp: list[float] = []

    active_probs: NDArray[np.float64] | None = None

    for cp_idx, n_curr in enumerate(checkpoints):
        arrival = np.zeros(n_curr + 1, dtype=np.float64)

        if cp_idx == 0:
            k_min, pmf = hypergeom_pmf_array(pop, K, n_curr)
            arrival[k_min : k_min + pmf.size] = pmf
        else:
            assert active_probs is not None
            n_prev = checkpoints[cp_idx - 1]
            dn = n_curr - n_prev
            n_rem = pop - n_prev

            # Only unstopped, reachable states with positive mass transition forward.
            active_ks = np.flatnonzero(active_probs > 0.0)
            if active_ks.size > 0:
                k_rems = K - active_ks
                trans = hypergeom_pmf_matrix(n_rem, k_rems, dn)
                for row_idx, k_prev in enumerate(active_ks):
                    k_prev_int = int(k_prev)
                    arrival[k_prev_int : k_prev_int + dn + 1] += (
                        active_probs[k_prev_int] * trans[row_idx]
                    )

        cp_mask = masks[cp_idx]
        pass_mass = float(np.sum(arrival[cp_mask.pass_mask]))
        fail_mass = float(np.sum(arrival[cp_mask.fail_mask]))
        inc_mass = float(np.sum(arrival[cp_mask.inconclusive_mask]))
        stop_mass = pass_mass + fail_mass + inc_mass

        pass_by_cp.append(pass_mass)
        fail_by_cp.append(fail_mass)
        stop_by_cp.append(stop_mass)

        p_pass_total += pass_mass
        p_fail_total += fail_mass
        p_inc_total += inc_mass
        expected_n += stop_mass * float(n_curr)

        # Stopped paths are explicitly removed and never enter subsequent checkpoints.
        active_probs = np.where(cp_mask.continue_mask, arrival, 0.0)

    is_acceptable = K <= config.k_accept_max
    p_error = p_fail_total if is_acceptable else p_pass_total
    p_correct = p_pass_total if is_acceptable else p_fail_total

    return OperatingPoint(
        K=K,
        population_size=pop,
        true_rate=K / pop,
        probability_pass=p_pass_total,
        probability_fail=p_fail_total,
        probability_inconclusive=p_inc_total,
        expected_n=expected_n,
        pass_by_checkpoint=tuple(pass_by_cp),
        fail_by_checkpoint=tuple(fail_by_cp),
        stop_by_checkpoint=tuple(stop_by_cp),
        is_acceptable=is_acceptable,
        p_decision_error=p_error,
        p_correct_decision=p_correct,
        decision_rate=p_pass_total + p_fail_total,
    )


def compute_operating_point(config: AuditConfig, K: int) -> OperatingPoint:
    """Compute exact operating characteristics for a single true count ``K``.

    Uses dynamic programming with conditional hypergeometric increments
    ``Delta X | (X_{n_prev} = k) ~ Hypergeom(N - n_prev, K - k, n_curr - n_prev)``
    while absorbing stopped paths at each checkpoint.

    Args:
        config: Validated :class:`AuditConfig` defining ``N``, checkpoints,
            tolerance, and alpha spending.
        K: True number of regressions in the population (``0 <= K <= N``).

    Returns:
        Exact :class:`OperatingPoint`.

    Raises:
        TypeError: If ``config`` or ``K`` has an invalid type.
        ValueError: If ``K`` lies outside ``[0, config.population_size]``.
    """
    if not isinstance(config, AuditConfig):
        raise TypeError(f"config must be an AuditConfig, got {type(config).__name__}.")
    true_k = _require_int("K", K)
    if true_k < 0 or true_k > config.population_size:
        raise ValueError(
            f"K must satisfy 0 <= K <= population_size ({config.population_size}), got {true_k}."
        )
    masks = _build_decision_masks(config)
    return _compute_operating_point_with_masks(config, true_k, masks)


def scan_operating_characteristics(
    config: AuditConfig,
    k_values: Sequence[int] | None = None,
) -> OperatingSweep:
    """Compute exact operating characteristics across all ``K = 0..N`` (or a subset).

    Precomputes checkpoint decision masks once and evaluates the exact dynamic
    program for every requested ``K``.

    Args:
        config: Validated :class:`AuditConfig`.
        k_values: Optional explicit sequence of ``K`` values to evaluate. Defaults
            to all integers ``0, 1, ..., config.population_size``.

    Returns:
        :class:`OperatingSweep` containing exact :class:`OperatingPoint` entries
        and summary error metrics.

    Raises:
        TypeError: If ``config`` or ``k_values`` has an invalid type.
        ValueError: If ``k_values`` is empty or contains values outside ``[0, N]``.
    """
    if not isinstance(config, AuditConfig):
        raise TypeError(f"config must be an AuditConfig, got {type(config).__name__}.")

    pop = config.population_size
    if k_values is None:
        ks = tuple(range(pop + 1))
    else:
        if isinstance(k_values, (str, bytes)) or not isinstance(k_values, Sequence):
            raise TypeError("k_values must be a sequence of integers.")
        if len(k_values) == 0:
            raise ValueError("k_values must be non-empty.")
        ks = tuple(_require_int("k_values element", val) for val in k_values)
        for val in ks:
            if val < 0 or val > pop:
                raise ValueError(
                    f"All k_values must satisfy 0 <= K <= population_size ({pop}), got {val}."
                )

    masks = _build_decision_masks(config)
    points = tuple(_compute_operating_point_with_masks(config, true_k, masks) for true_k in ks)
    return OperatingSweep(config=config, points=points)
