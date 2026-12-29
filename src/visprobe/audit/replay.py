"""Offline sequential audit replay over frozen paired evaluation tables.

Statistical scope notice:
    Offline replay evaluates sampling-order variability over a **single fixed
    frozen population** of paired outcomes ``(a_correct, b_correct)``. Repeated
    replays across random seeds quantify permutation/sampling-order uncertainty
    for that fixed population and do **not** represent independent online API
    runs, model version drift, or decoding stochasticity.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from visprobe.stats.sequential import AuditConfig, Decision, evaluate_checkpoint

REPLAY_SCOPE_NOTE: str = (
    "Offline replay measures sampling-order variability over a single fixed "
    "frozen population; it does not represent independent online API runs or "
    "live model variance."
)

STOPPING_BIAS_NOTE: str = (
    "Sample metrics observed at early stopping are conditional on the stopping "
    "event and are not unbiased point estimators; PASS/FAIL decisions rely "
    "solely on exact finite-population hypergeometric boundary tests."
)

REQUIRED_FROZEN_FIELDS: tuple[str, ...] = (
    "item_id",
    "tier",
    "a_correct",
    "b_correct",
)


def _require_non_empty_str(name: str, value: object, *, context: str = "") -> str:
    """Validate that ``value`` is a non-empty string."""
    prefix = f"{context}: " if context else ""
    if not isinstance(value, str):
        raise TypeError(f"{prefix}{name} must be a str, got {type(value).__name__}.")
    if not value.strip():
        raise ValueError(f"{prefix}{name} must be a non-empty string.")
    return value


def _require_int(name: str, value: int) -> int:
    """Validate that ``value`` is an integer (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    return value


def _parse_csv_bool(name: str, raw: object, *, context: str) -> bool:
    """Strictly parse a boolean cell from a CSV row."""
    if not isinstance(raw, str):
        raise ValueError(f"{context}: {name} must be a boolean string, got {raw!r}.")
    cleaned = raw.strip().lower()
    if cleaned in ("true", "1"):
        return True
    if cleaned in ("false", "0"):
        return False
    raise ValueError(
        f"{context}: {name} must be 'true'/'false'/'1'/'0', got {raw!r}."
    )


def _parse_json_bool(name: str, raw: object, *, context: str) -> bool:
    """Strictly validate a JSON boolean field."""
    if not isinstance(raw, bool):
        raise ValueError(f"{context}: {name} must be a boolean, got {raw!r}.")
    return raw


@dataclass(frozen=True)
class FrozenRecord:
    """One frozen paired evaluation outcome for a single item at one degradation tier.

    Attributes:
        item_id: Unique evaluation item identifier within the tier.
        tier: Degradation tier identifier (e.g., ``"256px"``, ``"128px"``, ``"96px"``).
        a_correct: Whether the model answered correctly under standard input ``A``.
        b_correct: Whether the model answered correctly under degraded input ``B``.
    """

    item_id: str
    tier: str
    a_correct: bool
    b_correct: bool

    def __post_init__(self) -> None:
        _require_non_empty_str("item_id", self.item_id)
        _require_non_empty_str("tier", self.tier)
        if not isinstance(self.a_correct, bool):
            raise TypeError(
                f"a_correct must be a bool, got {type(self.a_correct).__name__}."
            )
        if not isinstance(self.b_correct, bool):
            raise TypeError(
                f"b_correct must be a bool, got {type(self.b_correct).__name__}."
            )

    @property
    def is_regression(self) -> bool:
        """Return ``True`` iff this item regressed (``A=1 -> B=0``)."""
        return self.a_correct and not self.b_correct

    @property
    def is_recovery(self) -> bool:
        """Return ``True`` iff this item accidentally recovered (``A=0 -> B=1``)."""
        return (not self.a_correct) and self.b_correct

    @property
    def transition(self) -> str:
        """Return the paired transition label for this item."""
        if self.a_correct and self.b_correct:
            return "a1_b1_both_correct"
        if self.a_correct and not self.b_correct:
            return "a1_b0_regression"
        if not self.a_correct and self.b_correct:
            return "a0_b1_recovery"
        return "a0_b0_both_wrong"


def _detect_frozen_format(path: Path) -> str:
    """Detect whether ``path`` is CSV or JSONL based on extension or first line."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    if suffix in (".jsonl", ".ndjson"):
        return "jsonl"
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                return "jsonl" if stripped.startswith("{") else "csv"
    return "jsonl"


def load_frozen(path: str | Path) -> list[FrozenRecord]:
    """Load and validate frozen paired evaluation records from JSONL or CSV.

    Required fields/columns are ``item_id``, ``tier``, ``a_correct``, and
    ``b_correct``. Duplicate ``(item_id, tier)`` pairs are rejected.

    Args:
        path: Path to a JSONL or CSV file containing frozen records.

    Returns:
        Validated list of :class:`FrozenRecord` instances in file order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If syntax, required fields, boolean values, or uniqueness
            checks fail.
    """
    frozen_path = Path(path)
    fmt = _detect_frozen_format(frozen_path)
    records: list[FrozenRecord] = []
    seen_keys: set[tuple[str, str]] = set()

    if fmt == "jsonl":
        with frozen_path.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                context = f"{frozen_path}:{line_no}"
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{context}: invalid JSON ({exc.msg}).") from exc
                if not isinstance(obj, Mapping):
                    raise ValueError(
                        f"{context}: expected JSON object, got {type(obj).__name__}."
                    )
                missing = [f for f in REQUIRED_FROZEN_FIELDS if f not in obj]
                if missing:
                    raise ValueError(
                        f"{context}: missing required field(s): {', '.join(missing)}."
                    )
                item_id = _require_non_empty_str("item_id", obj["item_id"], context=context)
                tier = _require_non_empty_str("tier", obj["tier"], context=context)
                a_correct = _parse_json_bool("a_correct", obj["a_correct"], context=context)
                b_correct = _parse_json_bool("b_correct", obj["b_correct"], context=context)

                key = (item_id, tier)
                if key in seen_keys:
                    raise ValueError(
                        f"{context}: duplicate (item_id, tier) pair {key!r}."
                    )
                seen_keys.add(key)
                records.append(
                    FrozenRecord(
                        item_id=item_id,
                        tier=tier,
                        a_correct=a_correct,
                        b_correct=b_correct,
                    )
                )
    else:
        with frozen_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None:
                return []
            missing_cols = [f for f in REQUIRED_FROZEN_FIELDS if f not in reader.fieldnames]
            if missing_cols:
                raise ValueError(
                    f"{frozen_path}: missing required CSV column(s): {', '.join(missing_cols)}."
                )
            for row_no, row in enumerate(reader, start=2):
                context = f"{frozen_path}:{row_no}"
                if None in row:
                    raise ValueError(f"{context}: unexpected extra CSV column(s).")
                if all((val is None or (isinstance(val, str) and not val.strip())) for val in row.values()):
                    continue
                item_id = _require_non_empty_str("item_id", row["item_id"], context=context)
                tier = _require_non_empty_str("tier", row["tier"], context=context)
                a_correct = _parse_csv_bool("a_correct", row["a_correct"], context=context)
                b_correct = _parse_csv_bool("b_correct", row["b_correct"], context=context)

                key = (item_id, tier)
                if key in seen_keys:
                    raise ValueError(
                        f"{context}: duplicate (item_id, tier) pair {key!r}."
                    )
                seen_keys.add(key)
                records.append(
                    FrozenRecord(
                        item_id=item_id,
                        tier=tier,
                        a_correct=a_correct,
                        b_correct=b_correct,
                    )
                )

    return records


def compute_paired_metrics(records: Sequence[FrozenRecord]) -> dict[str, Any]:
    """Compute the 2x2 paired transition matrix and derived accuracy/regression rates.

    Satisfies the exact accounting identity
    ``accuracy_a - accuracy_b == regression_rate - recovery_rate``.

    Args:
        records: Non-empty sequence of :class:`FrozenRecord` entries.

    Returns:
        Dictionary containing ``count``, ``transition_matrix``, ``accuracy_a``,
        ``accuracy_b``, ``regression_rate``, and ``recovery_rate``.

    Raises:
        ValueError: If ``records`` is empty.
    """
    n = len(records)
    if n == 0:
        raise ValueError("Cannot compute paired metrics for an empty sequence of records.")

    a1_b1 = 0
    a1_b0 = 0
    a0_b1 = 0
    a0_b0 = 0
    for rec in records:
        if rec.a_correct and rec.b_correct:
            a1_b1 += 1
        elif rec.a_correct and not rec.b_correct:
            a1_b0 += 1
        elif not rec.a_correct and rec.b_correct:
            a0_b1 += 1
        else:
            a0_b0 += 1

    return {
        "count": n,
        "transition_matrix": {
            "a1_b1_both_correct": a1_b1,
            "a1_b0_regression": a1_b0,
            "a0_b1_recovery": a0_b1,
            "a0_b0_both_wrong": a0_b0,
        },
        "accuracy_a": (a1_b1 + a1_b0) / n,
        "accuracy_b": (a1_b1 + a0_b1) / n,
        "regression_rate": a1_b0 / n,
        "recovery_rate": a0_b1 / n,
    }


def _extract_validated_tier_records(
    records: Sequence[FrozenRecord],
    tier: str,
    config: AuditConfig,
) -> list[FrozenRecord]:
    """Filter ``records`` to ``tier`` and verify uniqueness and population size."""
    if not isinstance(config, AuditConfig):
        raise TypeError(f"config must be an AuditConfig, got {type(config).__name__}.")
    _require_non_empty_str("tier", tier)

    tier_records: list[FrozenRecord] = []
    seen_ids: set[str] = set()
    for idx, rec in enumerate(records):
        if not isinstance(rec, FrozenRecord):
            raise TypeError(
                f"records[{idx}] must be a FrozenRecord, got {type(rec).__name__}."
            )
        if rec.tier != tier:
            continue
        if rec.item_id in seen_ids:
            raise ValueError(f"Duplicate item_id {rec.item_id!r} found within tier {tier!r}.")
        seen_ids.add(rec.item_id)
        tier_records.append(rec)

    if not tier_records:
        available = sorted({r.tier for r in records if isinstance(r, FrozenRecord)})
        raise ValueError(
            f"No frozen records found for tier {tier!r}. Available tiers: {available}."
        )
    if len(tier_records) != config.population_size:
        raise ValueError(
            f"Tier {tier!r} contains {len(tier_records)} records, which does not match "
            f"config.population_size ({config.population_size})."
        )
    return tier_records


def _config_to_dict(config: AuditConfig) -> dict[str, Any]:
    """Serialize an :class:`AuditConfig` into a plain JSON-compatible dict."""
    return {
        "population_size": config.population_size,
        "checkpoints": list(config.checkpoints),
        "alpha_allocations": list(config.alpha_allocations),
        "tolerance": config.tolerance,
        "alpha_budget": config.alpha_budget,
        "k_accept_max": config.k_accept_max,
    }


def _population_truth_dict(
    tier_records: Sequence[FrozenRecord],
    config: AuditConfig,
) -> dict[str, Any]:
    """Compute ground-truth census statistics for the full frozen tier population."""
    metrics = compute_paired_metrics(tier_records)
    true_k = int(metrics["transition_matrix"]["a1_b0_regression"])
    is_acceptable = true_k <= config.k_accept_max
    return {
        "population_size": len(tier_records),
        "true_regressions_K": true_k,
        "k_accept_max": config.k_accept_max,
        "is_acceptable": is_acceptable,
        "true_regression_rate": metrics["regression_rate"],
        "true_recovery_rate": metrics["recovery_rate"],
        "true_accuracy_a": metrics["accuracy_a"],
        "true_accuracy_b": metrics["accuracy_b"],
        "transition_matrix": metrics["transition_matrix"],
    }


def replay_audit(
    records: Sequence[FrozenRecord],
    tier: str,
    config: AuditConfig,
    seed: int = 0,
) -> dict[str, Any]:
    """Replay a single sequential audit permutation over a frozen tier population.

    Permutes the frozen tier population deterministically with ``seed``, steps
    through the pre-specified checkpoints in ``config``, and stops at the first
    checkpoint whose exact hypergeometric test returns ``PASS``, ``FAIL``, or
    ``INCONCLUSIVE``.

    Note:
        This replay measures **sampling-order variability over a single fixed
        frozen population**, not independent online API evaluations.

    Args:
        records: Frozen evaluation records (may include multiple tiers).
        tier: Target degradation tier identifier to replay.
        config: Validated :class:`AuditConfig` whose ``population_size`` matches
            the number of records in ``tier``.
        seed: Integer random seed controlling the without-replacement ordering.

    Returns:
        Structured JSON-serializable report dictionary containing the terminal
        ``decision``, checkpoint trajectory, observed transition matrix and
        rates, call-count estimates, full frozen population truth, and explicit
        replay scope disclaimer.
    """
    validated_seed = _require_int("seed", seed)
    if validated_seed < 0:
        raise ValueError(f"seed must be >= 0, got {validated_seed}.")
    tier_records = _extract_validated_tier_records(records, tier, config)

    rng = np.random.default_rng(validated_seed)
    perm = rng.permutation(len(tier_records))
    ordered = [tier_records[int(i)] for i in perm]

    trajectory: list[dict[str, Any]] = []
    final_decision: Decision = Decision.INCONCLUSIVE
    n_stopped: int = config.checkpoints[-1]
    k_stopped: int = 0
    stopped_cp_idx: int = config.num_checkpoints - 1

    for cp_idx, n_curr in enumerate(config.checkpoints):
        sample_prefix = ordered[:n_curr]
        k_curr = sum(1 for rec in sample_prefix if rec.is_regression)
        res = evaluate_checkpoint(config, n=n_curr, k=k_curr, checkpoint_index=cp_idx)
        trajectory.append(
            {
                "checkpoint_index": res.checkpoint_index,
                "n": res.n,
                "k": res.k,
                "sample_regression_rate": res.k / res.n,
                "p_value_pass": res.p_value_pass,
                "p_value_fail": res.p_value_fail,
                "alpha_used": res.alpha_used,
                "alpha_threshold": res.alpha_threshold,
                "cumulative_alpha_used": res.cumulative_alpha_used,
                "decision": str(res.decision),
                "is_final_checkpoint": res.is_final_checkpoint,
            }
        )
        if res.decision is not Decision.CONTINUE:
            final_decision = res.decision
            n_stopped = res.n
            k_stopped = res.k
            stopped_cp_idx = cp_idx
            break

    stopped_metrics = compute_paired_metrics(ordered[:n_stopped])
    truth = _population_truth_dict(tier_records, config)
    is_acceptable = bool(truth["is_acceptable"])
    is_decision_error = (
        (final_decision is Decision.FAIL and is_acceptable)
        or (final_decision is Decision.PASS and not is_acceptable)
    )

    pop = config.population_size
    return {
        "tier": tier,
        "seed": validated_seed,
        "decision": str(final_decision),
        "n_stopped": n_stopped,
        "k_stopped": k_stopped,
        "stopped_checkpoint_index": stopped_cp_idx,
        "is_decision_error": is_decision_error,
        "checkpoints_trajectory": trajectory,
        "transition_matrix": stopped_metrics["transition_matrix"],
        "accuracy_a": stopped_metrics["accuracy_a"],
        "accuracy_b": stopped_metrics["accuracy_b"],
        "regression_rate": stopped_metrics["regression_rate"],
        "recovery_rate": stopped_metrics["recovery_rate"],
        "call_estimate": {
            "n_stopped": n_stopped,
            "calls_without_baseline_cache": 2 * n_stopped,
            "calls_with_baseline_cache": n_stopped,
            "full_census_calls": 2 * pop,
            "calls_saved_vs_full_census": 2 * (pop - n_stopped),
        },
        "population_truth": truth,
        "config": _config_to_dict(config),
        "stopping_bias_note": STOPPING_BIAS_NOTE,
        "replay_scope_note": REPLAY_SCOPE_NOTE,
    }


def multi_seed_replay(
    records: Sequence[FrozenRecord],
    tier: str,
    config: AuditConfig,
    seeds: Sequence[int] | int = 100,
    *,
    base_seed: int = 0,
) -> dict[str, Any]:
    """Aggregate offline replay across multiple sampling-order permutations.

    Explicitly quantifies **sampling-order variability over the same fixed
    frozen population** (not independent online model evaluations).

    Args:
        records: Frozen evaluation records (may include multiple tiers).
        tier: Target degradation tier identifier to replay.
        config: Validated :class:`AuditConfig`.
        seeds: Either a non-empty sequence of integer seeds, or a positive
            integer count ``M`` expanded to ``range(base_seed, base_seed + M)``.
        base_seed: Starting seed when ``seeds`` is an integer count.

    Returns:
        Structured summary dictionary containing decision counts and rates,
        conclusive rate, empirical decision-error rate, mean and P90 stopping
        sample sizes, call estimates, population truth, and explicit scope note.

    Raises:
        TypeError: If ``seeds`` or ``base_seed`` has an invalid type.
        ValueError: If ``seeds`` is empty or non-positive.
    """
    tier_records = _extract_validated_tier_records(records, tier, config)
    start_seed = _require_int("base_seed", base_seed)
    if start_seed < 0:
        raise ValueError(f"base_seed must be >= 0, got {start_seed}.")

    if isinstance(seeds, bool):
        raise TypeError("seeds must be an int or sequence of ints, got bool.")
    if isinstance(seeds, int):
        if seeds < 1:
            raise ValueError(f"seeds count must be >= 1, got {seeds}.")
        seed_list = list(range(start_seed, start_seed + seeds))
    elif isinstance(seeds, Sequence) and not isinstance(seeds, (str, bytes)):
        if len(seeds) == 0:
            raise ValueError("seeds sequence must be non-empty.")
        seed_list = [_require_int("seed", s) for s in seeds]
        for s in seed_list:
            if s < 0:
                raise ValueError(f"All seeds must be >= 0, got {s}.")
    else:
        raise TypeError(
            f"seeds must be an int or sequence of ints, got {type(seeds).__name__}."
        )

    pop = config.population_size
    is_reg = np.array([1 if r.is_regression else 0 for r in tier_records], dtype=np.int8)
    truth = _population_truth_dict(tier_records, config)
    is_acceptable = bool(truth["is_acceptable"])

    # Cache exact checkpoint decisions by (cp_idx, k) for fast multi-seed runs.
    decision_cache: dict[tuple[int, int], Decision] = {}
    counts: dict[str, int] = {
        str(Decision.PASS): 0,
        str(Decision.FAIL): 0,
        str(Decision.INCONCLUSIVE): 0,
    }
    stopped_ns: list[int] = []
    error_count = 0

    for seed in seed_list:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(pop)
        reg_ordered = is_reg[perm]

        final_decision = Decision.INCONCLUSIVE
        n_stopped = config.checkpoints[-1]

        for cp_idx, n_curr in enumerate(config.checkpoints):
            k_curr = int(np.sum(reg_ordered[:n_curr]))
            cache_key = (cp_idx, k_curr)
            decision = decision_cache.get(cache_key)
            if decision is None:
                decision = evaluate_checkpoint(
                    config, n=n_curr, k=k_curr, checkpoint_index=cp_idx
                ).decision
                decision_cache[cache_key] = decision
            if decision is not Decision.CONTINUE:
                final_decision = decision
                n_stopped = n_curr
                break

        counts[str(final_decision)] += 1
        stopped_ns.append(n_stopped)
        if (final_decision is Decision.FAIL and is_acceptable) or (
            final_decision is Decision.PASS and not is_acceptable
        ):
            error_count += 1

    num_runs = len(seed_list)
    ns_arr = np.asarray(stopped_ns, dtype=np.float64)
    mean_n = float(np.mean(ns_arr))
    p90_n = float(np.percentile(ns_arr, 90))

    decision_rates = {label: cnt / num_runs for label, cnt in counts.items()}
    conclusive_rate = (counts[str(Decision.PASS)] + counts[str(Decision.FAIL)]) / num_runs

    return {
        "tier": tier,
        "num_runs": num_runs,
        "seeds_summary": {
            "count": num_runs,
            "min_seed": min(seed_list),
            "max_seed": max(seed_list),
        },
        "decision_counts": counts,
        "decision_rates": decision_rates,
        "conclusive_rate": conclusive_rate,
        "decision_error_rate": error_count / num_runs,
        "mean_n": mean_n,
        "p90_n": p90_n,
        "min_n": int(np.min(ns_arr)),
        "max_n": int(np.max(ns_arr)),
        "mean_calls_without_baseline_cache": 2.0 * mean_n,
        "p90_calls_without_baseline_cache": 2.0 * p90_n,
        "mean_calls_with_baseline_cache": mean_n,
        "p90_calls_with_baseline_cache": p90_n,
        "population_truth": truth,
        "config": _config_to_dict(config),
        "replay_scope_note": REPLAY_SCOPE_NOTE,
    }
