"""Synthetic multi-seed baseline experiments for VisProbe.

IMPORTANT PROVENANCE NOTICE:
    All experiments in this module run on **SYNTHETIC** procedurally generated
    frozen evaluation tables (never real VLM responses). Multi-seed statistics
    measure sampling-order permutation variability over fixed synthetic
    populations, not independent live API evaluations.

Compares 6 methods:
    1. ``Full Census`` (full N=400 per tier, exact population truth reference)
    2. ``Fixed-N Exact`` (fixed n=200 exact hypergeometric test, alpha=0.05/tier)
    3. ``Naive Peeking`` (uncorrected per-step peeking n=1..200 at alpha=0.05,
       demonstrating decision-error inflation above the nominal 5% ceiling)
    4. ``Single-Tier Group Sequential`` (checkpoints [100, 150, 200],
       alphas [0.010, 0.015, 0.025] per tier)
    5. ``Rule-Policy Multi-Tier`` (guarded AuditSession + RulePolicy under
       global FWER alpha=0.05 and hard call budget=600)
    6. ``Scripted-Agent Multi-Tier`` (guarded AuditSession + ScriptedAgentPolicy
       under identical global FWER alpha=0.05 and hard call budget=600)
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from visprobe.agent.policies import RulePolicy, ScriptedAgentPolicy
from visprobe.agent.runner import run_agent
from visprobe.audit.replay import REPLAY_SCOPE_NOTE, FrozenRecord
from visprobe.audit.session import SHARED_PERMUTATION_RATIONALE, AuditSession
from visprobe.demo_data import (
    DEFAULT_DEMO_BASELINE_ACCURACY,
    DEFAULT_DEMO_POPULATION,
    DEFAULT_DEMO_RECOVERY_RATES,
    DEFAULT_DEMO_REGRESSION_RATES,
    DEFAULT_DEMO_SEED,
    SYNTHETIC_DATA_SOURCE,
    SYNTHETIC_NOTICE,
    generate_synthetic_frozen_records,
)
from visprobe.stats.hypergeom import hypergeom_cdf_exact, hypergeom_upper_tail_exact
from visprobe.stats.operating import compute_operating_point
from visprobe.stats.sequential import (
    AuditConfig,
    Decision,
    compute_k_accept_max,
    evaluate_checkpoint,
)

DEFAULT_CHECKPOINTS: tuple[int, ...] = (100, 150, 200)
DEFAULT_SINGLE_TIER_ALPHAS: tuple[float, ...] = (0.010, 0.015, 0.025)
DEFAULT_MULTI_TIER_ALPHAS: Mapping[str, tuple[float, ...]] = {
    "256px": (0.0025, 0.00375, 0.00625),
    "128px": (0.0050, 0.00750, 0.01250),
    "96px": (0.0025, 0.00375, 0.00625),
}
DEFAULT_TIER_ORDER: tuple[str, ...] = ("256px", "128px", "96px")
DEFAULT_TOLERANCE: float = 0.05
DEFAULT_GLOBAL_ALPHA: float = 0.05
DEFAULT_MULTI_TIER_BUDGET: int = 600
DEFAULT_HEALTH_CHECK_SIZE: int = 20
DEFAULT_BOUNDARY_K_VALUES: tuple[int, ...] = (
    0,
    4,
    8,
    12,
    16,
    18,
    19,
    20,
    21,
    22,
    24,
    28,
    32,
    40,
)

HONESTY_NOTE: str = (
    "On fixed pre-specified degradation tiers with identical statistical "
    "guardrails, Rule-Policy Multi-Tier and Scripted-Agent Multi-Tier achieve "
    "comparable (or tied) sample and call efficiency when budget covers all "
    "tiers. Any differences under tighter budgets stem solely from tier "
    "prioritization order (mild-to-aggressive vs middle-out), not superior "
    "statistical power. Both strictly obey the same global alpha <= 0.05 "
    "family-wise error ceiling."
)


def _precompute_naive_peeking_cutoffs(
    population_size: int,
    max_n: int,
    k_accept_max: int,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact uncorrected per-step PASS/FAIL rejection thresholds for n=1..max_n."""
    from fractions import Fraction

    half_alpha = Fraction(str(alpha)) / 2
    pass_max_k = np.full(max_n + 1, -1, dtype=np.int64)
    fail_min_k = np.full(max_n + 1, max_n + 1, dtype=np.int64)

    for n in range(1, max_n + 1):
        # Largest k such that P_{K=k_accept_max+1}(X <= k) <= alpha/2
        best_pass = -1
        for k in range(0, min(n, k_accept_max) + 1):
            if hypergeom_cdf_exact(k, population_size, k_accept_max + 1, n) <= half_alpha:
                best_pass = k
            else:
                break
        pass_max_k[n] = best_pass

        # Smallest k such that P_{K=k_accept_max}(X >= k) <= alpha/2
        best_fail = n + 1
        for k in range(n, -1, -1):
            if hypergeom_upper_tail_exact(k, population_size, k_accept_max, n) <= half_alpha:
                best_fail = k
            else:
                break
        fail_min_k[n] = best_fail

    return pass_max_k, fail_min_k


def _simulate_naive_peeking_single_perm(
    reg_ordered: np.ndarray,
    max_n: int,
    pass_max_k: np.ndarray,
    fail_min_k: np.ndarray,
) -> tuple[str, int]:
    """Run naive step-by-step peeking (n=1..max_n) on one binary regression vector."""
    cum_k = np.cumsum(reg_ordered[:max_n], dtype=np.int64)
    pass_hits = np.flatnonzero(cum_k <= pass_max_k[1 : max_n + 1])
    fail_hits = np.flatnonzero(cum_k >= fail_min_k[1 : max_n + 1])

    first_pass = int(pass_hits[0]) + 1 if pass_hits.size > 0 else max_n + 1
    first_fail = int(fail_hits[0]) + 1 if fail_hits.size > 0 else max_n + 1

    if first_pass <= max_n and first_pass < first_fail:
        return str(Decision.PASS), first_pass
    if first_fail <= max_n and first_fail < first_pass:
        return str(Decision.FAIL), first_fail
    return str(Decision.INCONCLUSIVE), max_n


def _precompute_sequential_decision_table(
    config: AuditConfig,
) -> dict[tuple[int, int], str]:
    """Precompute exact decisions for all ``(cp_idx, k)`` pairs of ``config``."""
    table: dict[tuple[int, int], str] = {}
    for cp_idx, n_curr in enumerate(config.checkpoints):
        for k in range(n_curr + 1):
            res = evaluate_checkpoint(config, n=n_curr, k=k, checkpoint_index=cp_idx)
            table[(cp_idx, k)] = str(res.decision)
    return table


def _simulate_sequential_single_perm(
    reg_ordered: np.ndarray,
    checkpoints: Sequence[int],
    decision_table: Mapping[tuple[int, int], str],
) -> tuple[str, int]:
    """Run a pre-specified sequential test on one binary regression vector."""
    for cp_idx, n_curr in enumerate(checkpoints):
        k_curr = int(np.sum(reg_ordered[:n_curr]))
        dec = decision_table[(cp_idx, k_curr)]
        if dec != str(Decision.CONTINUE):
            return dec, int(n_curr)
    return str(Decision.INCONCLUSIVE), int(checkpoints[-1])


def _is_decision_error(decision: str, is_acceptable: bool) -> bool:
    return (decision == str(Decision.FAIL) and is_acceptable) or (
        decision == str(Decision.PASS) and not is_acceptable
    )


def _summarize_tier_runs(
    decisions: Sequence[str],
    ns: Sequence[int],
    is_acceptable: bool,
) -> dict[str, Any]:
    num_runs = len(decisions)
    counts = {
        str(Decision.PASS): sum(1 for d in decisions if d == str(Decision.PASS)),
        str(Decision.FAIL): sum(1 for d in decisions if d == str(Decision.FAIL)),
        str(Decision.INCONCLUSIVE): sum(
            1 for d in decisions if d == str(Decision.INCONCLUSIVE)
        ),
    }
    rates = {k: v / num_runs for k, v in counts.items()}
    errors = sum(1 for d in decisions if _is_decision_error(d, is_acceptable))
    ns_arr = np.asarray(ns, dtype=np.float64)
    return {
        "decision_counts": counts,
        "decision_rates": rates,
        "conclusive_rate": (counts["PASS"] + counts["FAIL"]) / num_runs,
        "decision_error_rate": errors / num_runs,
        "mean_n": float(np.mean(ns_arr)),
        "p90_n": float(np.percentile(ns_arr, 90)),
        "min_n": int(np.min(ns_arr)),
        "max_n": int(np.max(ns_arr)),
    }


def _summarize_method_totals(
    *,
    method_name: str,
    scope: str,
    controls_error_bound: bool,
    per_tier_decisions: Mapping[str, list[str]],
    per_tier_ns: Mapping[str, list[int]],
    total_calls_with_cache: Sequence[int],
    total_calls_without_cache: Sequence[int],
    tier_truth: Mapping[str, Mapping[str, Any]],
    tier_order: Sequence[str],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    num_runs = len(total_calls_with_cache)
    per_tier_summary: dict[str, Any] = {}
    for tid in tier_order:
        per_tier_summary[tid] = _summarize_tier_runs(
            per_tier_decisions[tid],
            per_tier_ns[tid],
            bool(tier_truth[tid]["is_acceptable"]),
        )

    fwer_errors = 0
    total_ns: list[int] = []
    for run_idx in range(num_runs):
        run_err = False
        run_n_sum = 0
        for tid in tier_order:
            dec = per_tier_decisions[tid][run_idx]
            run_n_sum += per_tier_ns[tid][run_idx]
            if _is_decision_error(dec, bool(tier_truth[tid]["is_acceptable"])):
                run_err = True
        if run_err:
            fwer_errors += 1
        total_ns.append(run_n_sum)

    calls_cache_arr = np.asarray(total_calls_with_cache, dtype=np.float64)
    calls_nocache_arr = np.asarray(total_calls_without_cache, dtype=np.float64)
    total_ns_arr = np.asarray(total_ns, dtype=np.float64)

    out: dict[str, Any] = {
        "method": method_name,
        "scope": scope,
        "controls_nominal_error_bound": controls_error_bound,
        "num_seeds": num_runs,
        "family_wise_error_rate": fwer_errors / num_runs,
        "mean_total_n": float(np.mean(total_ns_arr)),
        "p90_total_n": float(np.percentile(total_ns_arr, 90)),
        "mean_total_calls": float(np.mean(calls_cache_arr)),
        "p90_total_calls": float(np.percentile(calls_cache_arr, 90)),
        "mean_total_calls_without_baseline_cache": float(np.mean(calls_nocache_arr)),
        "p90_total_calls_without_baseline_cache": float(
            np.percentile(calls_nocache_arr, 90)
        ),
        "per_tier": per_tier_summary,
    }
    if extra:
        out.update(dict(extra))
    return out


def _run_boundary_stress_suite(
    *,
    population_size: int,
    tolerance: float,
    checkpoints: Sequence[int],
    single_tier_alphas: Sequence[float],
    core_tier_alphas: Sequence[float],
    outer_tier_alphas: Sequence[float],
    k_values: Sequence[int],
    boundary_seeds: int,
    base_seed: int,
) -> dict[str, Any]:
    """Run boundary stress tests across K values to expose Naive Peeking error inflation."""
    max_n = int(checkpoints[-1])
    k_accept_max = compute_k_accept_max(population_size, tolerance)

    fixed_cfg = AuditConfig(
        population_size=population_size,
        checkpoints=[max_n],
        alpha_allocations=[0.05],
        tolerance=tolerance,
        alpha_budget=0.05,
    )
    seq_cfg = AuditConfig(
        population_size=population_size,
        checkpoints=list(checkpoints),
        alpha_allocations=list(single_tier_alphas),
        tolerance=tolerance,
        alpha_budget=0.05,
    )
    core_cfg = AuditConfig(
        population_size=population_size,
        checkpoints=list(checkpoints),
        alpha_allocations=list(core_tier_alphas),
        tolerance=tolerance,
        alpha_budget=float(sum(core_tier_alphas)),
    )
    outer_cfg = AuditConfig(
        population_size=population_size,
        checkpoints=list(checkpoints),
        alpha_allocations=list(outer_tier_alphas),
        tolerance=tolerance,
        alpha_budget=float(sum(outer_tier_alphas)),
    )

    fixed_table = _precompute_sequential_decision_table(fixed_cfg)
    seq_table = _precompute_sequential_decision_table(seq_cfg)
    core_table = _precompute_sequential_decision_table(core_cfg)
    outer_table = _precompute_sequential_decision_table(outer_cfg)
    naive_pass_k, naive_fail_k = _precompute_naive_peeking_cutoffs(
        population_size=population_size,
        max_n=max_n,
        k_accept_max=k_accept_max,
        alpha=0.05,
    )

    seed_list = list(range(base_seed, base_seed + boundary_seeds))
    perms = [np.random.default_rng(s).permutation(population_size) for s in seed_list]

    by_k: list[dict[str, Any]] = []
    for true_k in k_values:
        if true_k < 0 or true_k > population_size:
            continue
        is_acc = true_k <= k_accept_max
        vec = np.zeros(population_size, dtype=np.int8)
        if true_k > 0:
            vec[:true_k] = 1

        method_decs: dict[str, list[str]] = {
            "Fixed-N Exact": [],
            "Naive Peeking": [],
            "Single-Tier Group Sequential": [],
            "Multi-Tier Core Share": [],
            "Multi-Tier Outer Share": [],
        }
        method_ns: dict[str, list[int]] = {name: [] for name in method_decs}

        for perm in perms:
            ordered = vec[perm]

            d_fix, n_fix = _simulate_sequential_single_perm(
                ordered, fixed_cfg.checkpoints, fixed_table
            )
            method_decs["Fixed-N Exact"].append(d_fix)
            method_ns["Fixed-N Exact"].append(n_fix)

            d_naive, n_naive = _simulate_naive_peeking_single_perm(
                ordered, max_n, naive_pass_k, naive_fail_k
            )
            method_decs["Naive Peeking"].append(d_naive)
            method_ns["Naive Peeking"].append(n_naive)

            d_seq, n_seq = _simulate_sequential_single_perm(
                ordered, seq_cfg.checkpoints, seq_table
            )
            method_decs["Single-Tier Group Sequential"].append(d_seq)
            method_ns["Single-Tier Group Sequential"].append(n_seq)

            d_core, n_core = _simulate_sequential_single_perm(
                ordered, core_cfg.checkpoints, core_table
            )
            method_decs["Multi-Tier Core Share"].append(d_core)
            method_ns["Multi-Tier Core Share"].append(n_core)

            d_outer, n_outer = _simulate_sequential_single_perm(
                ordered, outer_cfg.checkpoints, outer_table
            )
            method_decs["Multi-Tier Outer Share"].append(d_outer)
            method_ns["Multi-Tier Outer Share"].append(n_outer)

        exact_fixed = compute_operating_point(fixed_cfg, true_k)
        exact_seq = compute_operating_point(seq_cfg, true_k)
        exact_core = compute_operating_point(core_cfg, true_k)
        exact_outer = compute_operating_point(outer_cfg, true_k)

        by_k.append(
            {
                "K": int(true_k),
                "true_rate": true_k / population_size,
                "is_acceptable": is_acc,
                "empirical": {
                    name: _summarize_tier_runs(method_decs[name], method_ns[name], is_acc)
                    for name in method_decs
                },
                "exact_dp": {
                    "Fixed-N Exact": {
                        "probability_pass": exact_fixed.probability_pass,
                        "probability_fail": exact_fixed.probability_fail,
                        "probability_inconclusive": exact_fixed.probability_inconclusive,
                        "p_decision_error": exact_fixed.p_decision_error,
                        "expected_n": exact_fixed.expected_n,
                    },
                    "Single-Tier Group Sequential": {
                        "probability_pass": exact_seq.probability_pass,
                        "probability_fail": exact_seq.probability_fail,
                        "probability_inconclusive": exact_seq.probability_inconclusive,
                        "p_decision_error": exact_seq.p_decision_error,
                        "expected_n": exact_seq.expected_n,
                    },
                    "Multi-Tier Core Share": {
                        "probability_pass": exact_core.probability_pass,
                        "probability_fail": exact_core.probability_fail,
                        "probability_inconclusive": exact_core.probability_inconclusive,
                        "p_decision_error": exact_core.p_decision_error,
                        "expected_n": exact_core.expected_n,
                    },
                    "Multi-Tier Outer Share": {
                        "probability_pass": exact_outer.probability_pass,
                        "probability_fail": exact_outer.probability_fail,
                        "probability_inconclusive": exact_outer.probability_inconclusive,
                        "p_decision_error": exact_outer.p_decision_error,
                        "expected_n": exact_outer.expected_n,
                    },
                },
            }
        )

    peak_naive = max(
        by_k, key=lambda row: row["empirical"]["Naive Peeking"]["decision_error_rate"]
    )
    peak_seq_exact = max(
        by_k, key=lambda row: row["exact_dp"]["Single-Tier Group Sequential"]["p_decision_error"]
    )
    peak_fixed_exact = max(
        by_k, key=lambda row: row["exact_dp"]["Fixed-N Exact"]["p_decision_error"]
    )

    return {
        "data_source": SYNTHETIC_DATA_SOURCE,
        "population_size": population_size,
        "tolerance": tolerance,
        "k_accept_max": k_accept_max,
        "num_seeds": boundary_seeds,
        "base_seed": base_seed,
        "naive_peeking_spec": f"every n=1..{max_n}, uncorrected two-sided alpha=0.05 (alpha/2=0.025)",
        "summary": {
            "naive_peeking_peak_error_rate": peak_naive["empirical"]["Naive Peeking"][
                "decision_error_rate"
            ],
            "naive_peeking_peak_K": peak_naive["K"],
            "single_tier_sequential_max_exact_error": peak_seq_exact["exact_dp"][
                "Single-Tier Group Sequential"
            ]["p_decision_error"],
            "single_tier_sequential_max_error_K": peak_seq_exact["K"],
            "fixed_n_max_exact_error": peak_fixed_exact["exact_dp"]["Fixed-N Exact"][
                "p_decision_error"
            ],
            "fixed_n_max_error_K": peak_fixed_exact["K"],
        },
        "by_K": by_k,
    }


def run_synthetic_baselines(
    *,
    num_seeds: int = 500,
    boundary_seeds: int = 1000,
    base_seed: int = 0,
    population_size: int = DEFAULT_DEMO_POPULATION,
    demo_generation_seed: int = DEFAULT_DEMO_SEED,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
    single_tier_alphas: Sequence[float] = DEFAULT_SINGLE_TIER_ALPHAS,
    multi_tier_alphas: Mapping[str, Sequence[float]] | None = None,
    tier_order: Sequence[str] = DEFAULT_TIER_ORDER,
    tolerance: float = DEFAULT_TOLERANCE,
    global_alpha: float = DEFAULT_GLOBAL_ALPHA,
    call_budget: int = DEFAULT_MULTI_TIER_BUDGET,
    health_check_size: int = DEFAULT_HEALTH_CHECK_SIZE,
    boundary_k_values: Sequence[int] = DEFAULT_BOUNDARY_K_VALUES,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all 6 baselines on SYNTHETIC frozen data and optionally write JSON.

    Args:
        num_seeds: Number of sampling-order permutations for the 3-tier benchmark.
        boundary_seeds: Number of permutations per ``K`` for boundary stress tests.
        base_seed: Starting seed for permutation sweeps.
        population_size: Synthetic finite population size ``N`` (default ``400``).
        demo_generation_seed: Seed for generating the frozen synthetic population.
        checkpoints: Pre-specified sample-size checkpoints (default ``(100, 150, 200)``).
        single_tier_alphas: Single-tier checkpoint alpha schedule (sum ``<= 0.05``).
        multi_tier_alphas: Per-tier alpha schedule (grand sum ``<= global_alpha``).
        tier_order: Mild-to-aggressive ordering of tiers.
        tolerance: Acceptable population regression rate threshold (default ``0.05``).
        global_alpha: Global family-wise error bound (default ``0.05``).
        call_budget: Hard uncached API call budget for multi-tier agent policies.
        health_check_size: Baseline-A health check prefix size for agent policies.
        boundary_k_values: True regression counts ``K`` for boundary error sweeps.
        output_path: Optional JSON output path (parent directories created automatically).

    Returns:
        Structured JSON-serializable experiment results dictionary explicitly
        marked ``SYNTHETIC``.
    """
    if isinstance(num_seeds, bool) or not isinstance(num_seeds, int) or num_seeds < 1:
        raise ValueError(f"num_seeds must be an int >= 1, got {num_seeds!r}.")
    if (
        isinstance(boundary_seeds, bool)
        or not isinstance(boundary_seeds, int)
        or boundary_seeds < 1
    ):
        raise ValueError(f"boundary_seeds must be an int >= 1, got {boundary_seeds!r}.")
    if isinstance(base_seed, bool) or not isinstance(base_seed, int) or base_seed < 0:
        raise ValueError(f"base_seed must be an int >= 0, got {base_seed!r}.")
    if (
        isinstance(health_check_size, bool)
        or not isinstance(health_check_size, int)
        or health_check_size < 0
    ):
        raise ValueError(
            f"health_check_size must be an int >= 0, got {health_check_size!r}."
        )
    session_hc_kwargs: dict[str, Any] = (
        {"health_check_sample_size": health_check_size}
        if health_check_size > 0
        else {}
    )

    tier_order_tuple = tuple(tier_order)
    resolved_multi_alphas = (
        {tid: tuple(DEFAULT_MULTI_TIER_ALPHAS[tid]) for tid in tier_order_tuple}
        if multi_tier_alphas is None
        else {tid: tuple(multi_tier_alphas[tid]) for tid in tier_order_tuple}
    )

    records: list[FrozenRecord] = generate_synthetic_frozen_records(
        population_size=population_size,
        seed=demo_generation_seed,
    )

    # Canonical sorted-ID binary regression arrays per tier (matching AuditSession ordering).
    by_tier_map: dict[str, dict[str, FrozenRecord]] = {tid: {} for tid in tier_order_tuple}
    for rec in records:
        if rec.tier in by_tier_map:
            by_tier_map[rec.tier][rec.item_id] = rec

    canonical_ids = sorted(by_tier_map[tier_order_tuple[0]].keys())
    reg_vectors: dict[str, np.ndarray] = {
        tid: np.array(
            [1 if by_tier_map[tid][item_id].is_regression else 0 for item_id in canonical_ids],
            dtype=np.int8,
        )
        for tid in tier_order_tuple
    }

    k_accept_max = compute_k_accept_max(population_size, tolerance)
    tier_truth: dict[str, dict[str, Any]] = {}
    for tid in tier_order_tuple:
        true_k = int(np.sum(reg_vectors[tid]))
        recs_tid = [by_tier_map[tid][item_id] for item_id in canonical_ids]
        a_acc = sum(1 for r in recs_tid if r.a_correct) / population_size
        b_acc = sum(1 for r in recs_tid if r.b_correct) / population_size
        rec_k = sum(1 for r in recs_tid if r.is_recovery)
        tier_truth[tid] = {
            "population_size": population_size,
            "true_regressions_K": true_k,
            "k_accept_max": k_accept_max,
            "is_acceptable": true_k <= k_accept_max,
            "true_regression_rate": true_k / population_size,
            "true_recovery_rate": rec_k / population_size,
            "true_accuracy_a": a_acc,
            "true_accuracy_b": b_acc,
        }

    max_n = int(checkpoints[-1])
    fixed_cfg = AuditConfig(
        population_size=population_size,
        checkpoints=[max_n],
        alpha_allocations=[0.05],
        tolerance=tolerance,
        alpha_budget=0.05,
    )
    seq_cfg = AuditConfig(
        population_size=population_size,
        checkpoints=list(checkpoints),
        alpha_allocations=list(single_tier_alphas),
        tolerance=tolerance,
        alpha_budget=0.05,
    )
    fixed_table = _precompute_sequential_decision_table(fixed_cfg)
    seq_table = _precompute_sequential_decision_table(seq_cfg)
    naive_pass_k, naive_fail_k = _precompute_naive_peeking_cutoffs(
        population_size=population_size,
        max_n=max_n,
        k_accept_max=k_accept_max,
        alpha=0.05,
    )

    method_names = (
        "Full Census",
        "Fixed-N Exact",
        "Naive Peeking",
        "Single-Tier Group Sequential",
        "Rule-Policy Multi-Tier",
        "Scripted-Agent Multi-Tier",
    )
    decisions_store: dict[str, dict[str, list[str]]] = {
        m: {tid: [] for tid in tier_order_tuple} for m in method_names
    }
    ns_store: dict[str, dict[str, list[int]]] = {
        m: {tid: [] for tid in tier_order_tuple} for m in method_names
    }
    calls_cache_store: dict[str, list[int]] = {m: [] for m in method_names}
    calls_nocache_store: dict[str, list[int]] = {m: [] for m in method_names}
    rule_guardrail_rejections = 0
    scripted_guardrail_rejections = 0
    rule_mean_steps: list[int] = []
    scripted_mean_steps: list[int] = []
    rule_alpha_spent: list[float] = []
    scripted_alpha_spent: list[float] = []

    seed_list = list(range(base_seed, base_seed + num_seeds))
    for seed in seed_list:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(population_size)

        # 1. Full Census
        for tid in tier_order_tuple:
            census_dec = (
                str(Decision.PASS)
                if tier_truth[tid]["is_acceptable"]
                else str(Decision.FAIL)
            )
            decisions_store["Full Census"][tid].append(census_dec)
            ns_store["Full Census"][tid].append(population_size)
        calls_cache_store["Full Census"].append(
            population_size * (1 + len(tier_order_tuple))
        )
        calls_nocache_store["Full Census"].append(
            2 * population_size * len(tier_order_tuple)
        )

        # 2. Fixed-N Exact (n = max_n per tier, alpha=0.05 per tier)
        fixed_ns_seed: list[int] = []
        for tid in tier_order_tuple:
            ordered = reg_vectors[tid][perm]
            d_fix, n_fix = _simulate_sequential_single_perm(
                ordered, fixed_cfg.checkpoints, fixed_table
            )
            decisions_store["Fixed-N Exact"][tid].append(d_fix)
            ns_store["Fixed-N Exact"][tid].append(n_fix)
            fixed_ns_seed.append(n_fix)
        calls_cache_store["Fixed-N Exact"].append(max(fixed_ns_seed) + sum(fixed_ns_seed))
        calls_nocache_store["Fixed-N Exact"].append(2 * sum(fixed_ns_seed))

        # 3. Naive Peeking (every n=1..max_n, uncorrected alpha=0.05)
        naive_ns_seed: list[int] = []
        for tid in tier_order_tuple:
            ordered = reg_vectors[tid][perm]
            d_naive, n_naive = _simulate_naive_peeking_single_perm(
                ordered, max_n, naive_pass_k, naive_fail_k
            )
            decisions_store["Naive Peeking"][tid].append(d_naive)
            ns_store["Naive Peeking"][tid].append(n_naive)
            naive_ns_seed.append(n_naive)
        calls_cache_store["Naive Peeking"].append(max(naive_ns_seed) + sum(naive_ns_seed))
        calls_nocache_store["Naive Peeking"].append(2 * sum(naive_ns_seed))

        # 4. Single-Tier Group Sequential (alpha=0.05 per tier, no budget cap)
        seq_ns_seed: list[int] = []
        for tid in tier_order_tuple:
            ordered = reg_vectors[tid][perm]
            d_seq, n_seq = _simulate_sequential_single_perm(
                ordered, seq_cfg.checkpoints, seq_table
            )
            decisions_store["Single-Tier Group Sequential"][tid].append(d_seq)
            ns_store["Single-Tier Group Sequential"][tid].append(n_seq)
            seq_ns_seed.append(n_seq)
        calls_cache_store["Single-Tier Group Sequential"].append(
            max(seq_ns_seed) + sum(seq_ns_seed)
        )
        calls_nocache_store["Single-Tier Group Sequential"].append(2 * sum(seq_ns_seed))

        # 5. Rule-Policy Multi-Tier (real AuditSession + RulePolicy via run_agent)
        rule_session = AuditSession(
            records,
            tier_checkpoints=checkpoints,
            tier_alpha_allocations=resolved_multi_alphas,
            tolerance=tolerance,
            global_alpha=global_alpha,
            call_budget=call_budget,
            seed=seed,
            data_source=SYNTHETIC_DATA_SOURCE,
            tier_order=tier_order_tuple,
            **session_hc_kwargs,
        )
        rule_run = run_agent(
            RulePolicy(health_check_size=health_check_size, inspect_limit=5),
            rule_session,
        )
        rule_report = rule_run["report"]
        assert rule_report is not None
        rule_guardrail_rejections += int(rule_run["guardrail_rejections"])
        rule_mean_steps.append(int(rule_run["total_steps"]))
        rule_alpha_spent.append(float(rule_report["alpha_ledger"]["total_spent"]))
        rule_ns_sum = 0
        for tid in tier_order_tuple:
            t_info = rule_report["tiers"][tid]
            decisions_store["Rule-Policy Multi-Tier"][tid].append(str(t_info["decision"]))
            n_val = int(t_info["n_sampled"])
            ns_store["Rule-Policy Multi-Tier"][tid].append(n_val)
            rule_ns_sum += n_val
        calls_cache_store["Rule-Policy Multi-Tier"].append(
            int(rule_report["call_accounting"]["budget_used"])
        )
        calls_nocache_store["Rule-Policy Multi-Tier"].append(
            2 * rule_ns_sum + int(rule_report["call_accounting"]["health_check_calls"])
        )

        # 6. Scripted-Agent Multi-Tier (real AuditSession + ScriptedAgentPolicy via run_agent)
        scripted_session = AuditSession(
            records,
            tier_checkpoints=checkpoints,
            tier_alpha_allocations=resolved_multi_alphas,
            tolerance=tolerance,
            global_alpha=global_alpha,
            call_budget=call_budget,
            seed=seed,
            data_source=SYNTHETIC_DATA_SOURCE,
            tier_order=tier_order_tuple,
            **session_hc_kwargs,
        )
        scripted_run = run_agent(
            ScriptedAgentPolicy(health_check_size=health_check_size, inspect_limit=5),
            scripted_session,
        )
        scripted_report = scripted_run["report"]
        assert scripted_report is not None
        scripted_guardrail_rejections += int(scripted_run["guardrail_rejections"])
        scripted_mean_steps.append(int(scripted_run["total_steps"]))
        scripted_alpha_spent.append(float(scripted_report["alpha_ledger"]["total_spent"]))
        scripted_ns_sum = 0
        for tid in tier_order_tuple:
            t_info = scripted_report["tiers"][tid]
            decisions_store["Scripted-Agent Multi-Tier"][tid].append(
                str(t_info["decision"])
            )
            n_val = int(t_info["n_sampled"])
            ns_store["Scripted-Agent Multi-Tier"][tid].append(n_val)
            scripted_ns_sum += n_val
        calls_cache_store["Scripted-Agent Multi-Tier"].append(
            int(scripted_report["call_accounting"]["budget_used"])
        )
        calls_nocache_store["Scripted-Agent Multi-Tier"].append(
            2 * scripted_ns_sum
            + int(scripted_report["call_accounting"]["health_check_calls"])
        )

    methods_summary: dict[str, Any] = {
        "Full Census": _summarize_method_totals(
            method_name="Full Census",
            scope="full_population_reference",
            controls_error_bound=True,
            per_tier_decisions=decisions_store["Full Census"],
            per_tier_ns=ns_store["Full Census"],
            total_calls_with_cache=calls_cache_store["Full Census"],
            total_calls_without_cache=calls_nocache_store["Full Census"],
            tier_truth=tier_truth,
            tier_order=tier_order_tuple,
        ),
        "Fixed-N Exact": _summarize_method_totals(
            method_name="Fixed-N Exact",
            scope="single_tier_per_tier_alpha_0.05",
            controls_error_bound=True,
            per_tier_decisions=decisions_store["Fixed-N Exact"],
            per_tier_ns=ns_store["Fixed-N Exact"],
            total_calls_with_cache=calls_cache_store["Fixed-N Exact"],
            total_calls_without_cache=calls_nocache_store["Fixed-N Exact"],
            tier_truth=tier_truth,
            tier_order=tier_order_tuple,
        ),
        "Naive Peeking": _summarize_method_totals(
            method_name="Naive Peeking",
            scope="uncorrected_stepwise_peeking_alpha_0.05",
            controls_error_bound=False,
            per_tier_decisions=decisions_store["Naive Peeking"],
            per_tier_ns=ns_store["Naive Peeking"],
            total_calls_with_cache=calls_cache_store["Naive Peeking"],
            total_calls_without_cache=calls_nocache_store["Naive Peeking"],
            tier_truth=tier_truth,
            tier_order=tier_order_tuple,
        ),
        "Single-Tier Group Sequential": _summarize_method_totals(
            method_name="Single-Tier Group Sequential",
            scope="single_tier_per_tier_alpha_0.05",
            controls_error_bound=True,
            per_tier_decisions=decisions_store["Single-Tier Group Sequential"],
            per_tier_ns=ns_store["Single-Tier Group Sequential"],
            total_calls_with_cache=calls_cache_store["Single-Tier Group Sequential"],
            total_calls_without_cache=calls_nocache_store["Single-Tier Group Sequential"],
            tier_truth=tier_truth,
            tier_order=tier_order_tuple,
        ),
        "Rule-Policy Multi-Tier": _summarize_method_totals(
            method_name="Rule-Policy Multi-Tier",
            scope="multi_tier_global_fwer_0.05_budgeted",
            controls_error_bound=True,
            per_tier_decisions=decisions_store["Rule-Policy Multi-Tier"],
            per_tier_ns=ns_store["Rule-Policy Multi-Tier"],
            total_calls_with_cache=calls_cache_store["Rule-Policy Multi-Tier"],
            total_calls_without_cache=calls_nocache_store["Rule-Policy Multi-Tier"],
            tier_truth=tier_truth,
            tier_order=tier_order_tuple,
            extra={
                "call_budget": call_budget,
                "mean_steps": float(np.mean(rule_mean_steps)),
                "total_guardrail_rejections": rule_guardrail_rejections,
                "mean_global_alpha_spent": float(np.mean(rule_alpha_spent)),
            },
        ),
        "Scripted-Agent Multi-Tier": _summarize_method_totals(
            method_name="Scripted-Agent Multi-Tier",
            scope="multi_tier_global_fwer_0.05_budgeted",
            controls_error_bound=True,
            per_tier_decisions=decisions_store["Scripted-Agent Multi-Tier"],
            per_tier_ns=ns_store["Scripted-Agent Multi-Tier"],
            total_calls_with_cache=calls_cache_store["Scripted-Agent Multi-Tier"],
            total_calls_without_cache=calls_nocache_store["Scripted-Agent Multi-Tier"],
            tier_truth=tier_truth,
            tier_order=tier_order_tuple,
            extra={
                "call_budget": call_budget,
                "mean_steps": float(np.mean(scripted_mean_steps)),
                "total_guardrail_rejections": scripted_guardrail_rejections,
                "mean_global_alpha_spent": float(np.mean(scripted_alpha_spent)),
            },
        ),
    }

    boundary_suite = _run_boundary_stress_suite(
        population_size=population_size,
        tolerance=tolerance,
        checkpoints=checkpoints,
        single_tier_alphas=single_tier_alphas,
        core_tier_alphas=resolved_multi_alphas[tier_order_tuple[len(tier_order_tuple) // 2]],
        outer_tier_alphas=resolved_multi_alphas[tier_order_tuple[0]],
        k_values=boundary_k_values,
        boundary_seeds=boundary_seeds,
        base_seed=base_seed,
    )

    results: dict[str, Any] = {
        "data_source": SYNTHETIC_DATA_SOURCE,
        "synthetic_notice": SYNTHETIC_NOTICE,
        "replay_scope_note": REPLAY_SCOPE_NOTE,
        "shared_permutation_rationale": SHARED_PERMUTATION_RATIONALE,
        "honesty_note": HONESTY_NOTE,
        "experiment_config": {
            "population_size": population_size,
            "demo_generation_seed": demo_generation_seed,
            "baseline_accuracy": DEFAULT_DEMO_BASELINE_ACCURACY,
            "preset_regression_rates": dict(DEFAULT_DEMO_REGRESSION_RATES),
            "preset_recovery_rates": dict(DEFAULT_DEMO_RECOVERY_RATES),
            "tolerance": tolerance,
            "k_accept_max": k_accept_max,
            "global_alpha": global_alpha,
            "checkpoints": list(checkpoints),
            "single_tier_alphas": list(single_tier_alphas),
            "multi_tier_alphas": {k: list(v) for k, v in resolved_multi_alphas.items()},
            "tier_order": list(tier_order_tuple),
            "multi_tier_call_budget": call_budget,
            "health_check_size": health_check_size,
            "num_seeds": num_seeds,
            "boundary_seeds": boundary_seeds,
            "base_seed": base_seed,
        },
        "synthetic_population_truth": tier_truth,
        "multi_tier_baselines": methods_summary,
        "boundary_stress_suite": boundary_suite,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps(results, indent=2, ensure_ascii=True) + "\n",
            encoding="utf-8",
        )

    return results
