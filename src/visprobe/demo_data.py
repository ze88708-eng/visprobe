"""Deterministic SYNTHETIC demo dataset generator for offline VisProbe replay.

IMPORTANT:
    All records produced by this module are **SYNTHETIC** (procedurally
    generated from fixed preset regression/recovery rates with a fixed random
    seed). They are provided exclusively for zero-API-key demonstration,
    reproducibility checks, and unit testing, and must **never** be presented
    as real vision-language model evaluation results.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from visprobe.audit.replay import FrozenRecord

SYNTHETIC_DATA_SOURCE: str = "SYNTHETIC"
SYNTHETIC_NOTICE: str = (
    "SYNTHETIC DEMO DATA -- deterministically generated from preset rates for "
    "offline testing and demonstration; NOT real VLM evaluation results."
)

DEFAULT_DEMO_SEED: int = 42
DEFAULT_DEMO_POPULATION: int = 400
DEFAULT_DEMO_BASELINE_ACCURACY: float = 0.85

# Preset ground-truth regression rates (1% / 3% / 8% at N=400 -> K = 4 / 12 / 32).
DEFAULT_DEMO_REGRESSION_RATES: Mapping[str, float] = {
    "256px": 0.01,
    "128px": 0.03,
    "96px": 0.08,
}

# Preset accidental recovery rates (A=0 -> B=1) illustrating why net accuracy
# drop (Acc(A) - Acc(B) = R_harm - R_recovery) understates regression rate.
DEFAULT_DEMO_RECOVERY_RATES: Mapping[str, float] = {
    "256px": 0.005,
    "128px": 0.015,
    "96px": 0.03,
}


def generate_synthetic_frozen_records(
    *,
    population_size: int = DEFAULT_DEMO_POPULATION,
    seed: int = DEFAULT_DEMO_SEED,
    tier_regression_rates: Mapping[str, float] | None = None,
    tier_recovery_rates: Mapping[str, float] | None = None,
    baseline_accuracy: float = DEFAULT_DEMO_BASELINE_ACCURACY,
) -> list[FrozenRecord]:
    """Generate a deterministic SYNTHETIC multi-tier frozen evaluation table.

    All tiers share the exact same baseline ``a_correct`` outcomes per
    ``item_id`` (representing a shared standard-resolution input ``A``).
    For each tier, exact integer counts ``round(rate * population_size)`` of
    regressions (``A=1 -> B=0``) and recoveries (``A=0 -> B=1``) are assigned
    deterministically using ``seed``.

    Args:
        population_size: Number of synthetic items per tier (default ``400``).
        seed: Fixed integer seed ensuring deterministic generation.
        tier_regression_rates: Mapping from tier name to exact target
            regression rate in ``[0.0, 1.0]``. Defaults to
            ``{"256px": 0.01, "128px": 0.03, "96px": 0.08}``.
        tier_recovery_rates: Optional mapping from tier name to exact target
            recovery rate in ``[0.0, 1.0]``. Defaults to
            ``{"256px": 0.005, "128px": 0.015, "96px": 0.03}`` when default
            regression tiers are used, or ``0.0`` for unspecified custom tiers.
        baseline_accuracy: Fraction of items correct under standard input ``A``.

    Returns:
        Deterministic list of :class:`FrozenRecord` entries across all tiers.
        Every ``item_id`` carries the ``synthetic_item_`` prefix.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If parameter bounds are violated or requested regression /
            recovery counts exceed available baseline-correct / baseline-wrong
            items.
    """
    if isinstance(population_size, bool) or not isinstance(population_size, int):
        raise TypeError(
            f"population_size must be an int, got {type(population_size).__name__}."
        )
    if population_size < 1:
        raise ValueError(f"population_size must be >= 1, got {population_size}.")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}.")
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}.")

    if isinstance(baseline_accuracy, bool) or not isinstance(
        baseline_accuracy, (int, float)
    ):
        raise TypeError(
            f"baseline_accuracy must be numeric, got {type(baseline_accuracy).__name__}."
        )
    if not math.isfinite(baseline_accuracy) or not (0.0 <= baseline_accuracy <= 1.0):
        raise ValueError(
            f"baseline_accuracy must lie in [0.0, 1.0], got {baseline_accuracy}."
        )

    reg_rates = (
        dict(DEFAULT_DEMO_REGRESSION_RATES)
        if tier_regression_rates is None
        else dict(tier_regression_rates)
    )
    if not reg_rates:
        raise ValueError("tier_regression_rates must be non-empty.")

    if tier_recovery_rates is None:
        rec_rates = {
            tier: DEFAULT_DEMO_RECOVERY_RATES.get(tier, 0.0) for tier in reg_rates
        }
    else:
        rec_rates = {tier: float(tier_recovery_rates.get(tier, 0.0)) for tier in reg_rates}

    # Domain-separate generation RNG from raw replay seeds so passing the same
    # integer seed to both generation and replay never correlates permutations.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 0x56504445]))

    n_a_correct = int(round(baseline_accuracy * population_size))
    n_a_wrong = population_size - n_a_correct

    all_indices = rng.permutation(population_size)
    a_correct_indices = all_indices[:n_a_correct]
    a_wrong_indices = all_indices[n_a_correct:]
    a_correct_mask = np.zeros(population_size, dtype=np.bool_)
    a_correct_mask[a_correct_indices] = True

    # Deterministic priority orderings within baseline-correct and baseline-wrong
    # pools so stronger tiers naturally nest weaker tiers when rates increase.
    harm_order = rng.permutation(a_correct_indices)
    recovery_order = rng.permutation(a_wrong_indices)

    records: list[FrozenRecord] = []
    for tier, reg_rate in reg_rates.items():
        if not isinstance(tier, str) or not tier.strip():
            raise ValueError(f"Tier name must be a non-empty string, got {tier!r}.")
        if isinstance(reg_rate, bool) or not isinstance(reg_rate, (int, float)):
            raise TypeError(f"Regression rate for {tier!r} must be numeric.")
        if not math.isfinite(reg_rate) or not (0.0 <= reg_rate <= 1.0):
            raise ValueError(
                f"Regression rate for {tier!r} must lie in [0.0, 1.0], got {reg_rate}."
            )

        rec_rate = rec_rates[tier]
        if isinstance(rec_rate, bool) or not isinstance(rec_rate, (int, float)):
            raise TypeError(f"Recovery rate for {tier!r} must be numeric.")
        if not math.isfinite(rec_rate) or not (0.0 <= rec_rate <= 1.0):
            raise ValueError(
                f"Recovery rate for {tier!r} must lie in [0.0, 1.0], got {rec_rate}."
            )

        k_harm = int(round(reg_rate * population_size))
        k_rec = int(round(rec_rate * population_size))

        if k_harm > n_a_correct:
            raise ValueError(
                f"Tier {tier!r}: requested {k_harm} regressions exceeds "
                f"{n_a_correct} baseline-correct items."
            )
        if k_rec > n_a_wrong:
            raise ValueError(
                f"Tier {tier!r}: requested {k_rec} recoveries exceeds "
                f"{n_a_wrong} baseline-wrong items."
            )

        b_correct_mask = a_correct_mask.copy()
        if k_harm > 0:
            b_correct_mask[harm_order[:k_harm]] = False
        if k_rec > 0:
            b_correct_mask[recovery_order[:k_rec]] = True

        for idx in range(population_size):
            records.append(
                FrozenRecord(
                    item_id=f"synthetic_item_{idx:04d}",
                    tier=tier,
                    a_correct=bool(a_correct_mask[idx]),
                    b_correct=bool(b_correct_mask[idx]),
                )
            )

    return records


def write_synthetic_demo_jsonl(
    path: str | Path,
    *,
    population_size: int = DEFAULT_DEMO_POPULATION,
    seed: int = DEFAULT_DEMO_SEED,
    tier_regression_rates: Mapping[str, float] | None = None,
    tier_recovery_rates: Mapping[str, float] | None = None,
    baseline_accuracy: float = DEFAULT_DEMO_BASELINE_ACCURACY,
) -> Path:
    """Write deterministic SYNTHETIC frozen demo records to a JSONL file.

    Every JSON line is explicitly tagged with ``"data_source": "SYNTHETIC"`` and
    a synthetic disclaimer so it cannot be mistaken for real model outputs.

    Args:
        path: Output JSONL file path (parent directories created if needed).
        population_size: Number of synthetic items per tier (default ``400``).
        seed: Fixed integer seed.
        tier_regression_rates: Optional custom tier-to-regression-rate mapping.
        tier_recovery_rates: Optional custom tier-to-recovery-rate mapping.
        baseline_accuracy: Fraction of items correct under standard input ``A``.

    Returns:
        Resolved :class:`~pathlib.Path` written.
    """
    records = generate_synthetic_frozen_records(
        population_size=population_size,
        seed=seed,
        tier_regression_rates=tier_regression_rates,
        tier_recovery_rates=tier_recovery_rates,
        baseline_accuracy=baseline_accuracy,
    )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            row = {
                "item_id": rec.item_id,
                "tier": rec.tier,
                "a_correct": rec.a_correct,
                "b_correct": rec.b_correct,
                "data_source": SYNTHETIC_DATA_SOURCE,
                "synthetic_notice": SYNTHETIC_NOTICE,
            }
            fh.write(json.dumps(row, ensure_ascii=True) + "\n")
    return out_path
