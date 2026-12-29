"""Publication-quality matplotlib figures for VisProbe experiments.

Generates 4 figures with restrained professional styling and explicit
``EXACT DP`` / ``SYNTHETIC`` provenance labels derived strictly from the
actual experiment configuration and computed results:
    1. ``decision_probabilities.png``: Exact dynamic-programming operating
       curves across all ``K in 0..N`` (single-tier vs multi-tier split).
    2. ``expected_sample_size.png``: Exact expected stopping sample size
       ``E[N_stop]`` vs ``K/N`` alongside multi-tier total call counts.
    3. ``naive_vs_sequential.png``: Decision error rate comparison contrasting
       uncorrected Naive Peeking observations with exact DP guardrail bounds.
    4. ``agent_trajectory.png``: Complete guarded audit trajectory plotting
       per-tier ``n / k / decisions`` and step-by-step budget & alpha ledger.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from visprobe.agent.policies import RulePolicy
from visprobe.agent.runner import run_agent
from visprobe.audit.session import AuditSession
from visprobe.demo_data import (
    DEFAULT_DEMO_BASELINE_ACCURACY,
    DEFAULT_DEMO_POPULATION,
    DEFAULT_DEMO_SEED,
    SYNTHETIC_DATA_SOURCE,
    generate_synthetic_frozen_records,
)
from visprobe.experiments.baselines import (
    DEFAULT_CHECKPOINTS,
    DEFAULT_GLOBAL_ALPHA,
    DEFAULT_HEALTH_CHECK_SIZE,
    DEFAULT_MULTI_TIER_ALPHAS,
    DEFAULT_MULTI_TIER_BUDGET,
    DEFAULT_SINGLE_TIER_ALPHAS,
    DEFAULT_TIER_ORDER,
    DEFAULT_TOLERANCE,
    run_synthetic_baselines,
)
from visprobe.stats.operating import scan_operating_characteristics
from visprobe.stats.sequential import AuditConfig

# Restrained, colorblind-safe professional palette.
_NAVY = "#1F4E79"
_CRIMSON = "#B83A2D"
_AMBER = "#C97A1D"
_TEAL = "#2A7B6F"
_SLATE = "#5C6B7A"
_CHARCOAL = "#22272E"
_LIGHT_GRID = "#E2E8F0"
_BG_SAFE = "#EEF6F2"
_BG_UNSAFE = "#FDF2F0"
_TIER_FALLBACK_COLORS: tuple[str, ...] = (_TEAL, _NAVY, _CRIMSON, _AMBER, _SLATE)
_ALPHA_SPEC_RE = re.compile(r"alpha\s*=\s*([0-9]+(?:\.[0-9]+)?)")


def _style_axis(ax: Any) -> None:
    """Apply clean publication styling to a Matplotlib Axes."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors=_CHARCOAL, labelsize=9)
    ax.grid(True, linestyle="--", linewidth=0.6, color=_LIGHT_GRID, alpha=0.9)
    ax.set_axisbelow(True)


def _save_figure(fig: Figure, output_path: Path, dpi: int = 200) -> Path:
    """Render and save a standalone Figure via Agg without global pyplot state."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    FigureCanvasAgg(fig)
    fig.savefig(str(output_path), dpi=dpi, bbox_inches="tight", facecolor="white")
    return output_path


def _exact_alpha_budget(alphas: Sequence[float]) -> float:
    """Return a float alpha_budget guaranteed ``>= sum(alphas)`` in exact rationals."""
    exact_sum = sum((Fraction(str(float(a))) for a in alphas), Fraction(0))
    budget = float(exact_sum)
    if Fraction(str(budget)) < exact_sum:
        budget = math.nextafter(budget, math.inf)
    return budget


def _fmt_alpha(value: float, min_decimals: int = 3) -> str:
    """Format an alpha value cleanly without truncating significant digits."""
    s = f"{float(value):.6f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    if "." in s:
        decimals = len(s.split(".")[1])
        if decimals < min_decimals:
            return f"{float(value):.{min_decimals}f}"
    return s


def _fmt_pct(rate: float) -> str:
    """Format a proportion in [0, 1] as a concise percentage string."""
    pct = float(rate) * 100.0
    nearest = round(pct)
    if abs(pct - nearest) < 1e-6:
        return f"{int(nearest)}%"
    cleaned = f"{pct:.2f}".rstrip("0").rstrip(".")
    return f"{cleaned}%"


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    """Return singular or plural word form matching ``count``."""
    if count == 1:
        return singular
    return plural if plural is not None else f"{singular}s"


def _resolve_zoom_max_k(
    population_size: int,
    k_accept_max: int,
    zoom_max_k: int | None,
) -> int:
    """Resolve the upper K display bound for operating-characteristic figures."""
    if zoom_max_k is not None:
        return min(max(1, int(zoom_max_k)), population_size)
    if k_accept_max > 0:
        default_k = max(k_accept_max * 3, 1)
    else:
        default_k = max(10, int(round(0.15 * population_size)))
    return min(population_size, default_k)


def _derive_tier_labels(
    tier_order: Sequence[str],
    multi_tier_alphas: Mapping[str, Sequence[float]],
) -> tuple[str, str, str, str]:
    """Derive representative core/outer tier IDs and human-readable labels."""
    ordered = list(tier_order)
    core_tier = ordered[len(ordered) // 2]
    other_tiers = [t for t in ordered if t != core_tier]
    outer_tier = other_tiers[0] if other_tiers else core_tier

    core_label = f"Core {core_tier}"
    outer_sched = tuple(float(x) for x in multi_tier_alphas[outer_tier])
    matching_outer = [
        t
        for t in other_tiers
        if tuple(float(x) for x in multi_tier_alphas[t]) == outer_sched
    ]
    if len(matching_outer) > 1:
        if all(t.endswith("px") and len(t) > 2 for t in matching_outer):
            outer_label = "Outer " + "/".join(t[:-2] for t in matching_outer) + "px"
        else:
            outer_label = "Outer " + "/".join(matching_outer)
    else:
        outer_label = f"Outer {outer_tier}"

    return core_tier, outer_tier, core_label, outer_label


def _build_decision_probabilities_figure(
    *,
    population_size: int = DEFAULT_DEMO_POPULATION,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
    single_tier_alphas: Sequence[float] = DEFAULT_SINGLE_TIER_ALPHAS,
    core_tier_alphas: Sequence[float] = DEFAULT_MULTI_TIER_ALPHAS["128px"],
    outer_tier_alphas: Sequence[float] = DEFAULT_MULTI_TIER_ALPHAS["256px"],
    tolerance: float = DEFAULT_TOLERANCE,
    global_alpha: float | None = None,
    core_tier_label: str | None = None,
    outer_tier_label: str | None = None,
    zoom_max_k: int | None = None,
) -> Figure:
    """Construct the ``decision_probabilities.png`` Figure from exact DP."""
    single_cfg = AuditConfig(
        population_size=population_size,
        checkpoints=list(checkpoints),
        alpha_allocations=list(single_tier_alphas),
        tolerance=tolerance,
        alpha_budget=_exact_alpha_budget(single_tier_alphas),
    )
    core_cfg = AuditConfig(
        population_size=population_size,
        checkpoints=list(checkpoints),
        alpha_allocations=list(core_tier_alphas),
        tolerance=tolerance,
        alpha_budget=_exact_alpha_budget(core_tier_alphas),
    )
    outer_cfg = AuditConfig(
        population_size=population_size,
        checkpoints=list(checkpoints),
        alpha_allocations=list(outer_tier_alphas),
        tolerance=tolerance,
        alpha_budget=_exact_alpha_budget(outer_tier_alphas),
    )

    core_label = core_tier_label if core_tier_label is not None else "Core tier"
    outer_label = outer_tier_label if outer_tier_label is not None else "Outer tier"

    # Full exact DP sweep across ALL K = 0..N.
    single_sweep = scan_operating_characteristics(single_cfg)
    core_sweep = scan_operating_characteristics(core_cfg)
    outer_sweep = scan_operating_characteristics(outer_cfg)

    max_k = _resolve_zoom_max_k(population_size, single_cfg.k_accept_max, zoom_max_k)
    rates_pct = np.array([pt.true_rate * 100.0 for pt in single_sweep[: max_k + 1]])
    tol_pct = tolerance * 100.0
    tol_str = _fmt_pct(tolerance)
    x_right = float(rates_pct[-1])
    x_offset = max(0.20, x_right * 0.017)

    fig = Figure(figsize=(11.2, 4.6), facecolor="white")
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, sharey=ax1)

    for ax in (ax1, ax2):
        _style_axis(ax)
        ax.axvspan(0.0, min(tol_pct, x_right), color=_BG_SAFE, alpha=0.55, zorder=0)
        if tol_pct < x_right:
            ax.axvspan(tol_pct, x_right, color=_BG_UNSAFE, alpha=0.45, zorder=0)
        if 0.0 <= tol_pct <= x_right:
            ax.axvline(tol_pct, color=_CRIMSON, linestyle="--", linewidth=1.2, zorder=2)

    # Panel A: Single-Tier Exact Sequential
    p_pass_s = [pt.probability_pass for pt in single_sweep[: max_k + 1]]
    p_fail_s = [pt.probability_fail for pt in single_sweep[: max_k + 1]]
    p_inc_s = [pt.probability_inconclusive for pt in single_sweep[: max_k + 1]]

    ax1.plot(rates_pct, p_pass_s, color=_NAVY, linewidth=2.1, label="P(PASS)")
    ax1.plot(rates_pct, p_fail_s, color=_CRIMSON, linewidth=2.1, label="P(FAIL)")
    ax1.plot(
        rates_pct,
        p_inc_s,
        color=_AMBER,
        linewidth=1.8,
        linestyle="-.",
        label="P(INCONCLUSIVE)",
    )
    ax1.set_title(
        f"Single-Tier Sequential (alpha={_fmt_alpha(single_cfg.total_alpha)})\n"
        f"Max exact error = {single_sweep.max_decision_error:.4f}",
        fontsize=10.5,
        fontweight="bold",
        color=_CHARCOAL,
        pad=8,
    )
    ax1.set_xlabel("True Population Regression Rate K / N (%)", fontsize=9.5, color=_CHARCOAL)
    ax1.set_ylabel("Exact Decision Probability", fontsize=9.5, color=_CHARCOAL)
    ax1.set_xlim(0.0, x_right)
    ax1.set_ylim(-0.02, 1.04)
    if 0.0 <= tol_pct <= x_right:
        tol_x = tol_pct + x_offset if tol_pct <= x_right * 0.72 else tol_pct - x_offset
        tol_ha = "left" if tol_pct <= x_right * 0.72 else "right"
        ax1.text(
            tol_x,
            0.95,
            f"Tolerance {tol_str}\n(K={single_cfg.k_accept_max})",
            fontsize=8.2,
            color=_CRIMSON,
            va="top",
            ha=tol_ha,
        )
    ax1.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.5,
        loc="center right",
        bbox_to_anchor=(0.98, 0.48),
    )

    # Panel B: Multi-Tier Alpha Split Tradeoff
    p_pass_c = [pt.probability_pass for pt in core_sweep[: max_k + 1]]
    p_fail_c = [pt.probability_fail for pt in core_sweep[: max_k + 1]]
    p_inc_c = [pt.probability_inconclusive for pt in core_sweep[: max_k + 1]]
    p_inc_o = [pt.probability_inconclusive for pt in outer_sweep[: max_k + 1]]

    core_a_str = _fmt_alpha(core_cfg.total_alpha)
    outer_a_str = _fmt_alpha(outer_cfg.total_alpha)

    ax2.plot(
        rates_pct,
        p_pass_c,
        color=_NAVY,
        linewidth=2.0,
        label=f"{core_label} P(PASS) (a={core_a_str})",
    )
    ax2.plot(
        rates_pct,
        p_fail_c,
        color=_CRIMSON,
        linewidth=2.0,
        label=f"{core_label} P(FAIL) (a={core_a_str})",
    )
    ax2.plot(
        rates_pct,
        p_inc_c,
        color=_AMBER,
        linewidth=1.8,
        linestyle="-.",
        label=f"{core_label} P(INCONCLUSIVE)",
    )
    ax2.plot(
        rates_pct,
        p_inc_o,
        color=_SLATE,
        linewidth=1.6,
        linestyle=":",
        label=f"{outer_label} P(INCONCLUSIVE) (a={outer_a_str})",
    )
    if global_alpha is not None:
        panel_b_head = f"Multi-Tier Alpha Split (Global FWER <= {_fmt_alpha(global_alpha)})"
    else:
        panel_b_head = f"Multi-Tier Alpha Split (Core a={core_a_str}, Outer a={outer_a_str})"
    ax2.set_title(
        f"{panel_b_head}\n"
        f"Core max err={core_sweep.max_decision_error:.4f}, "
        f"Outer={outer_sweep.max_decision_error:.4f}",
        fontsize=10.5,
        fontweight="bold",
        color=_CHARCOAL,
        pad=8,
    )
    ax2.set_xlabel("True Population Regression Rate K / N (%)", fontsize=9.5, color=_CHARCOAL)
    ax2.set_xlim(0.0, x_right)
    ax2.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=7.9,
        loc="lower right",
        bbox_to_anchor=(0.98, 0.20),
    )

    fig.suptitle(
        f"Exact Finite-Population Operating Curves (EXACT DP, N={population_size}, "
        f"checkpoints={list(checkpoints)})",
        fontsize=12,
        fontweight="bold",
        color=_CHARCOAL,
        y=0.98,
    )

    if max_k < population_size:
        tail_min_p_fail = min(
            min(pt.probability_fail for pt in sweep[max_k + 1 :])
            for sweep in (single_sweep, core_sweep, outer_sweep)
        )
        if tail_min_p_fail >= 0.9999:
            tail_clause = f"for K > {max_k}, min P(FAIL) >= 0.9999"
        else:
            tail_clause = f"for K > {max_k}, min P(FAIL) = {tail_min_p_fail:.4f}"
        range_clause = f"zoomed to 0%-{_fmt_pct(x_right / 100.0)}; {tail_clause}"
    else:
        range_clause = "full K range shown"

    single_max_inc = max(pt.probability_inconclusive for pt in single_sweep)
    core_max_inc = max(pt.probability_inconclusive for pt in core_sweep)
    outer_max_inc = max(pt.probability_inconclusive for pt in outer_sweep)

    fig.text(
        0.5,
        0.01,
        f"Source: EXACT Dynamic Programming across all K=0..{population_size} ({range_clause}). "
        f"Peak P(INCONCLUSIVE) near {tol_str}: single={single_max_inc:.3f}, "
        f"{core_label}={core_max_inc:.3f}, {outer_label}={outer_max_inc:.3f}.",
        ha="center",
        fontsize=8.2,
        color=_SLATE,
    )
    fig.subplots_adjust(top=0.80, bottom=0.16, wspace=0.14)
    return fig


def plot_decision_probabilities(
    output_path: str | Path,
    *,
    population_size: int = DEFAULT_DEMO_POPULATION,
    checkpoints: Sequence[int] = DEFAULT_CHECKPOINTS,
    single_tier_alphas: Sequence[float] = DEFAULT_SINGLE_TIER_ALPHAS,
    core_tier_alphas: Sequence[float] = DEFAULT_MULTI_TIER_ALPHAS["128px"],
    outer_tier_alphas: Sequence[float] = DEFAULT_MULTI_TIER_ALPHAS["256px"],
    tolerance: float = DEFAULT_TOLERANCE,
    global_alpha: float | None = None,
    core_tier_label: str | None = None,
    outer_tier_label: str | None = None,
    zoom_max_k: int | None = None,
    dpi: int = 200,
) -> Path:
    """Generate ``decision_probabilities.png`` from exact DP across all ``K=0..N``."""
    fig = _build_decision_probabilities_figure(
        population_size=population_size,
        checkpoints=checkpoints,
        single_tier_alphas=single_tier_alphas,
        core_tier_alphas=core_tier_alphas,
        outer_tier_alphas=outer_tier_alphas,
        tolerance=tolerance,
        global_alpha=global_alpha,
        core_tier_label=core_tier_label,
        outer_tier_label=outer_tier_label,
        zoom_max_k=zoom_max_k,
    )
    return _save_figure(fig, Path(output_path), dpi=dpi)


def _build_expected_sample_size_figure(
    *,
    baseline_results: Mapping[str, Any] | None = None,
    population_size: int | None = None,
    checkpoints: Sequence[int] | None = None,
    single_tier_alphas: Sequence[float] | None = None,
    core_tier_alphas: Sequence[float] | None = None,
    outer_tier_alphas: Sequence[float] | None = None,
    tolerance: float | None = None,
    core_tier_label: str | None = None,
    outer_tier_label: str | None = None,
    zoom_max_k: int | None = None,
) -> Figure:
    """Construct the ``expected_sample_size.png`` Figure from exact DP and baselines."""
    if baseline_results is None:
        init_pop = DEFAULT_DEMO_POPULATION if population_size is None else int(population_size)
        init_cps = tuple(DEFAULT_CHECKPOINTS if checkpoints is None else checkpoints)
        init_single = tuple(
            DEFAULT_SINGLE_TIER_ALPHAS if single_tier_alphas is None else single_tier_alphas
        )
        init_tol = DEFAULT_TOLERANCE if tolerance is None else float(tolerance)
        init_multi: Mapping[str, Sequence[float]] | None = None
        init_global = DEFAULT_GLOBAL_ALPHA
        if core_tier_alphas is not None or outer_tier_alphas is not None:
            resolved_core = tuple(
                DEFAULT_MULTI_TIER_ALPHAS["128px"]
                if core_tier_alphas is None
                else core_tier_alphas
            )
            resolved_outer = tuple(
                DEFAULT_MULTI_TIER_ALPHAS["256px"]
                if outer_tier_alphas is None
                else outer_tier_alphas
            )
            init_multi = {
                "256px": resolved_outer,
                "128px": resolved_core,
                "96px": resolved_outer,
            }
            init_global = max(
                DEFAULT_GLOBAL_ALPHA,
                _exact_alpha_budget([*resolved_outer, *resolved_core, *resolved_outer]),
            )
        baseline_results = run_synthetic_baselines(
            num_seeds=100,
            boundary_seeds=100,
            population_size=init_pop,
            checkpoints=init_cps,
            single_tier_alphas=init_single,
            multi_tier_alphas=init_multi,
            tolerance=init_tol,
            global_alpha=init_global,
        )

    exp_cfg = baseline_results["experiment_config"]
    exp_pop = int(exp_cfg["population_size"])
    exp_cps = [int(c) for c in exp_cfg["checkpoints"]]
    exp_tier_order = list(exp_cfg["tier_order"])
    exp_multi_alphas = exp_cfg["multi_tier_alphas"]
    derived_core_tid, derived_outer_tid, derived_core_label, derived_outer_label = (
        _derive_tier_labels(exp_tier_order, exp_multi_alphas)
    )

    resolved_pop = exp_pop if population_size is None else int(population_size)
    resolved_cps = exp_cps if checkpoints is None else [int(c) for c in checkpoints]
    resolved_single_alphas = (
        list(exp_cfg["single_tier_alphas"])
        if single_tier_alphas is None
        else list(single_tier_alphas)
    )
    resolved_core_alphas = (
        list(exp_multi_alphas[derived_core_tid])
        if core_tier_alphas is None
        else list(core_tier_alphas)
    )
    resolved_outer_alphas = (
        list(exp_multi_alphas[derived_outer_tid])
        if outer_tier_alphas is None
        else list(outer_tier_alphas)
    )
    resolved_tol = float(exp_cfg["tolerance"]) if tolerance is None else float(tolerance)
    core_label = derived_core_label if core_tier_label is None else core_tier_label
    outer_label = derived_outer_label if outer_tier_label is None else outer_tier_label

    single_cfg = AuditConfig(
        population_size=resolved_pop,
        checkpoints=resolved_cps,
        alpha_allocations=resolved_single_alphas,
        tolerance=resolved_tol,
        alpha_budget=_exact_alpha_budget(resolved_single_alphas),
    )
    core_cfg = AuditConfig(
        population_size=resolved_pop,
        checkpoints=resolved_cps,
        alpha_allocations=resolved_core_alphas,
        tolerance=resolved_tol,
        alpha_budget=_exact_alpha_budget(resolved_core_alphas),
    )
    outer_cfg = AuditConfig(
        population_size=resolved_pop,
        checkpoints=resolved_cps,
        alpha_allocations=resolved_outer_alphas,
        tolerance=resolved_tol,
        alpha_budget=_exact_alpha_budget(resolved_outer_alphas),
    )

    max_k = _resolve_zoom_max_k(resolved_pop, single_cfg.k_accept_max, zoom_max_k)
    k_range = list(range(max_k + 1))
    single_sweep = scan_operating_characteristics(single_cfg, k_values=k_range)
    core_sweep = scan_operating_characteristics(core_cfg, k_values=k_range)
    outer_sweep = scan_operating_characteristics(outer_cfg, k_values=k_range)

    rates_pct = np.array([pt.true_rate * 100.0 for pt in single_sweep])
    tol_pct = resolved_tol * 100.0
    tol_str = _fmt_pct(resolved_tol)
    max_cp = resolved_cps[-1]
    min_en = min(
        min(pt.expected_n for pt in sw) for sw in (single_sweep, core_sweep, outer_sweep)
    )
    y_low = max(0.0, min(float(resolved_cps[0]), min_en) - max(10.0, 0.05 * max_cp))
    y_high = max_cp + max(12.0, 0.11 * max_cp)

    fig = Figure(figsize=(11.6, 4.7), facecolor="white")
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    _style_axis(ax1)
    _style_axis(ax2)

    # Panel A: Exact DP E[N_stop] vs K/N
    ax1.axhline(
        max_cp,
        color=_SLATE,
        linestyle="--",
        linewidth=1.4,
        label=f"Fixed-N Exact (n={max_cp}; Full Census={resolved_pop})",
    )
    ax1.plot(
        rates_pct,
        [pt.expected_n for pt in single_sweep],
        color=_NAVY,
        linewidth=2.2,
        label=f"Single-Tier Group Sequential (a={_fmt_alpha(single_cfg.total_alpha, min_decimals=2)})",
    )
    ax1.plot(
        rates_pct,
        [pt.expected_n for pt in core_sweep],
        color=_TEAL,
        linewidth=1.9,
        linestyle="-.",
        label=f"Multi-Tier {core_label} (a={_fmt_alpha(core_cfg.total_alpha)})",
    )
    ax1.plot(
        rates_pct,
        [pt.expected_n for pt in outer_sweep],
        color=_AMBER,
        linewidth=1.8,
        linestyle=":",
        label=f"Multi-Tier {outer_label} (a={_fmt_alpha(outer_cfg.total_alpha)})",
    )
    x_right = float(rates_pct[-1])
    if 0.0 <= tol_pct <= x_right:
        ax1.axvline(tol_pct, color=_CRIMSON, linestyle="--", linewidth=1.1, alpha=0.8)
    ax1.set_title(
        "Exact Expected Stopping Sample Size E[N_stop]\n(EXACT DP per Tier)",
        fontsize=10.5,
        fontweight="bold",
        color=_CHARCOAL,
        pad=8,
    )
    ax1.set_xlabel("True Population Regression Rate K / N (%)", fontsize=9.5, color=_CHARCOAL)
    ax1.set_ylabel("Expected Sample Size E[N_stop]", fontsize=9.5, color=_CHARCOAL)
    ax1.set_xlim(0.0, x_right)
    ax1.set_ylim(y_low, y_high)
    if 0.0 <= tol_pct <= x_right:
        x_offset = max(0.20, x_right * 0.017)
        tol_x = tol_pct + x_offset if tol_pct <= x_right * 0.70 else tol_pct - x_offset
        tol_ha = "left" if tol_pct <= x_right * 0.70 else "right"
        ax1.text(
            tol_x,
            max_cp + (y_high - max_cp) * 0.27,
            f"Tolerance {tol_str} (K={single_cfg.k_accept_max})",
            fontsize=8.2,
            color=_CRIMSON,
            va="bottom",
            ha=tol_ha,
        )
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0, loc="lower right")

    # Panel B: Multi-Tier Total Calls (Mean & P90 with Baseline-A Cache)
    methods = baseline_results["multi_tier_baselines"]
    data_source = str(baseline_results.get("data_source", SYNTHETIC_DATA_SOURCE))
    exp_max_cp = exp_cps[-1]
    n_tiers = len(exp_tier_order)
    exp_budget = int(exp_cfg["multi_tier_call_budget"])
    num_seeds = int(exp_cfg["num_seeds"])

    bar_specs = [
        ("Full Census", f"Full Census\n({exp_pop}/tier)", _SLATE),
        ("Fixed-N Exact", f"Fixed-N Exact\n({exp_max_cp}/tier)", "#4A6FA5"),
        ("Single-Tier Group Sequential", "Single-Tier\nSequential", _NAVY),
        ("Rule-Policy Multi-Tier", "Rule-Policy\nMulti-Tier", _TEAL),
        ("Scripted-Agent Multi-Tier", "Scripted-Agent\nMulti-Tier", "#3D9970"),
        ("Naive Peeking", "Naive Peeking*\n(uncorrected)", _CRIMSON),
    ]
    labels = [spec[1] for spec in bar_specs]
    means = [float(methods[spec[0]]["mean_total_calls"]) for spec in bar_specs]
    p90s = [float(methods[spec[0]]["p90_total_calls"]) for spec in bar_specs]
    colors = [spec[2] for spec in bar_specs]

    y_pos = np.arange(len(bar_specs))
    bars = ax2.barh(y_pos, means, height=0.56, color=colors, alpha=0.88, edgecolor="none")
    ax2.scatter(
        p90s,
        y_pos,
        color=_CHARCOAL,
        marker="D",
        s=34,
        zorder=4,
        label="P90 total calls",
    )
    max_bar = max(max(means), max(p90s), 1.0)
    text_pad = max_bar * 0.0175
    for bar, mean_v, p90_v in zip(bars, means, p90s):
        x_text = max(mean_v, p90_v) + text_pad
        ax2.text(
            x_text,
            bar.get_y() + bar.get_height() / 2,
            f"{mean_v:.0f} (P90 {p90_v:.0f})",
            va="center",
            ha="left",
            fontsize=8.2,
            color=_CHARCOAL,
        )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, max_bar * 1.38)
    ax2.set_xlabel(
        f"Total API Calls Across {n_tiers} Tiers (with Baseline-A Cache)",
        fontsize=9.5,
        color=_CHARCOAL,
    )
    ax2.set_title(
        f"{n_tiers}-Tier Audit Call Cost Comparison\n"
        f"({data_source} Frozen Replay, {num_seeds} {_plural(num_seeds, 'seed')})",
        fontsize=10.5,
        fontweight="bold",
        color=_CHARCOAL,
        pad=8,
    )
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.2, loc="lower right")

    fig.suptitle(
        f"Sample-Size & Query-Budget Efficiency: Exact DP vs. {data_source} {n_tiers}-Tier Baselines",
        fontsize=12,
        fontweight="bold",
        color=_CHARCOAL,
        y=0.98,
    )

    truth = baseline_results.get("synthetic_population_truth", {})
    tier_rate_parts = [
        f"{tid}={_fmt_pct(float(truth[tid]['true_regression_rate']))}"
        for tid in exp_tier_order
        if tid in truth
    ]
    pool_detail = ", ".join(tier_rate_parts)
    if pool_detail:
        pool_detail += "; "
    naive_fwer_pct = float(methods["Naive Peeking"]["family_wise_error_rate"]) * 100.0

    fig.text(
        0.5,
        0.01,
        f"Left: EXACT DP per tier (N={resolved_pop}, checkpoints={resolved_cps}). "
        f"Right: {data_source} {n_tiers}-tier frozen pool ({pool_detail}multi-tier budget={exp_budget}). "
        f"*Naive Peeking is uncorrected (observed {n_tiers}-tier FWER={naive_fwer_pct:.1f}%).",
        ha="center",
        fontsize=8.2,
        color=_SLATE,
    )
    fig.subplots_adjust(top=0.80, bottom=0.16, wspace=0.34)
    return fig


def plot_expected_sample_size(
    output_path: str | Path,
    *,
    baseline_results: Mapping[str, Any] | None = None,
    population_size: int | None = None,
    checkpoints: Sequence[int] | None = None,
    single_tier_alphas: Sequence[float] | None = None,
    core_tier_alphas: Sequence[float] | None = None,
    outer_tier_alphas: Sequence[float] | None = None,
    tolerance: float | None = None,
    core_tier_label: str | None = None,
    outer_tier_label: str | None = None,
    zoom_max_k: int | None = None,
    dpi: int = 200,
) -> Path:
    """Generate ``expected_sample_size.png`` (EXACT DP E[N_stop] + multi-tier calls)."""
    fig = _build_expected_sample_size_figure(
        baseline_results=baseline_results,
        population_size=population_size,
        checkpoints=checkpoints,
        single_tier_alphas=single_tier_alphas,
        core_tier_alphas=core_tier_alphas,
        outer_tier_alphas=outer_tier_alphas,
        tolerance=tolerance,
        core_tier_label=core_tier_label,
        outer_tier_label=outer_tier_label,
        zoom_max_k=zoom_max_k,
    )
    return _save_figure(fig, Path(output_path), dpi=dpi)


def _build_naive_vs_sequential_figure(
    *,
    baseline_results: Mapping[str, Any] | None = None,
) -> Figure:
    """Construct the ``naive_vs_sequential.png`` Figure from boundary stress results."""
    if baseline_results is None:
        baseline_results = run_synthetic_baselines(num_seeds=100, boundary_seeds=300)

    stress = baseline_results["boundary_stress_suite"]
    exp_cfg = baseline_results.get("experiment_config", {})
    rows = stress["by_K"]
    data_source = str(stress.get("data_source", SYNTHETIC_DATA_SOURCE))
    pop = int(stress["population_size"])
    tol = float(stress["tolerance"])
    tol_pct = tol * 100.0
    tol_str = _fmt_pct(tol)
    k_accept_max = int(stress["k_accept_max"])
    num_seeds = int(stress["num_seeds"])

    cps = exp_cfg.get("checkpoints", DEFAULT_CHECKPOINTS)
    max_n = int(cps[-1])
    single_alphas = exp_cfg.get("single_tier_alphas", DEFAULT_SINGLE_TIER_ALPHAS)
    single_alpha = float(sum(Fraction(str(float(a))) for a in single_alphas))

    tier_order = list(exp_cfg.get("tier_order", DEFAULT_TIER_ORDER))
    multi_alphas = exp_cfg.get("multi_tier_alphas", DEFAULT_MULTI_TIER_ALPHAS)
    core_tier = tier_order[len(tier_order) // 2]
    core_alpha = float(sum(Fraction(str(float(a))) for a in multi_alphas[core_tier]))

    spec_match = _ALPHA_SPEC_RE.search(str(stress.get("naive_peeking_spec", "")))
    nominal_alpha = float(spec_match.group(1)) if spec_match is not None else 0.05
    ceiling_pct = nominal_alpha * 100.0

    ks = np.array([int(r["K"]) for r in rows])
    rates_pct = np.array([float(r["true_rate"]) * 100.0 for r in rows])

    naive_err = np.array(
        [float(r["empirical"]["Naive Peeking"]["decision_error_rate"]) * 100.0 for r in rows]
    )
    fixed_emp = np.array(
        [float(r["empirical"]["Fixed-N Exact"]["decision_error_rate"]) * 100.0 for r in rows]
    )
    seq_emp = np.array(
        [
            float(r["empirical"]["Single-Tier Group Sequential"]["decision_error_rate"])
            * 100.0
            for r in rows
        ]
    )
    fixed_exact = np.array(
        [float(r["exact_dp"]["Fixed-N Exact"]["p_decision_error"]) * 100.0 for r in rows]
    )
    seq_exact = np.array(
        [
            float(r["exact_dp"]["Single-Tier Group Sequential"]["p_decision_error"]) * 100.0
            for r in rows
        ]
    )
    core_exact = np.array(
        [float(r["exact_dp"]["Multi-Tier Core Share"]["p_decision_error"]) * 100.0 for r in rows]
    )

    fig = Figure(figsize=(9.4, 4.9), facecolor="white")
    ax = fig.add_subplot(1, 1, 1)
    _style_axis(ax)

    x_left_data = float(rates_pct[0])
    x_right_data = float(rates_pct[-1])
    if x_left_data < tol_pct:
        ax.axvspan(x_left_data, min(tol_pct, x_right_data), color=_BG_SAFE, alpha=0.55, zorder=0)
    if tol_pct < x_right_data:
        ax.axvspan(max(tol_pct, x_left_data), x_right_data, color=_BG_UNSAFE, alpha=0.45, zorder=0)
    ax.axhline(
        ceiling_pct,
        color=_CRIMSON,
        linestyle="--",
        linewidth=1.5,
        zorder=2,
        label=f"Nominal Error Ceiling (alpha = {ceiling_pct:.1f}%)",
    )
    if x_left_data <= tol_pct <= x_right_data:
        ax.axvline(tol_pct, color=_SLATE, linestyle=":", linewidth=1.2, zorder=2)

    seed_word = _plural(num_seeds, "seed")
    ax.plot(
        rates_pct,
        naive_err,
        color=_CRIMSON,
        linewidth=2.3,
        marker="o",
        markersize=5.5,
        label=f"Naive Peeking (every n=1..{max_n}, uncorrected, {num_seeds} {seed_word})",
        zorder=4,
    )
    ax.plot(
        rates_pct,
        seq_exact,
        color=_NAVY,
        linewidth=2.1,
        label=(
            "Single-Tier Group Sequential "
            f"(EXACT DP, alpha={_fmt_alpha(single_alpha, min_decimals=2)})"
        ),
        zorder=3,
    )
    ax.scatter(
        rates_pct,
        seq_emp,
        color=_NAVY,
        marker="s",
        s=26,
        alpha=0.8,
        zorder=4,
        label=f"Single-Tier Group Sequential (empirical, {num_seeds} {seed_word})",
    )
    ax.plot(
        rates_pct,
        fixed_exact,
        color=_TEAL,
        linewidth=1.8,
        linestyle="-.",
        label=f"Fixed-N Exact (n={max_n}, EXACT DP, alpha={_fmt_alpha(nominal_alpha, min_decimals=2)})",
        zorder=3,
    )
    ax.scatter(
        rates_pct,
        fixed_emp,
        color=_TEAL,
        marker="^",
        s=24,
        alpha=0.75,
        zorder=4,
    )
    ax.plot(
        rates_pct,
        core_exact,
        color=_AMBER,
        linewidth=1.7,
        linestyle=":",
        label=f"Multi-Tier Core Share (EXACT DP, alpha={_fmt_alpha(core_alpha)})",
        zorder=3,
    )

    peak_idx = int(np.argmax(naive_err))
    peak_rate = float(rates_pct[peak_idx])
    peak_val = float(naive_err[peak_idx])
    peak_k = int(ks[peak_idx])
    max_guarded_exact_pct = max(
        float(np.max(seq_exact)),
        float(np.max(fixed_exact)),
        float(np.max(core_exact)),
    )
    y_top = max(peak_val * 1.24, ceiling_pct * 2.2, max_guarded_exact_pct * 1.5, 11.0)
    x_span = max(x_right_data - x_left_data, 1.0)

    if peak_val > 0.0:
        if peak_rate <= x_left_data + 0.62 * x_span:
            text_x = peak_rate + 0.135 * x_span
        else:
            text_x = peak_rate - 0.30 * x_span
        text_y = peak_val - 1.4 if peak_val >= 3.0 else peak_val + 2.0
        ax.annotate(
            f"Naive Peeking observed peak:\n{peak_val:.1f}% at K={peak_k} ({peak_rate:.2f}%)",
            xy=(peak_rate, peak_val),
            xytext=(text_x, text_y),
            fontsize=8.8,
            fontweight="bold",
            color=_CRIMSON,
            arrowprops={"arrowstyle": "->", "color": _CRIMSON, "lw": 1.3},
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": _CRIMSON,
                "alpha": 0.96,
            },
            zorder=6,
        )
    else:
        anchor_x = (
            tol_pct
            if x_left_data <= tol_pct <= x_right_data
            else float(rates_pct[len(rates_pct) // 2])
        )
        text_x = (
            anchor_x + 0.10 * x_span
            if anchor_x <= x_left_data + 0.60 * x_span
            else anchor_x - 0.30 * x_span
        )
        ax.annotate(
            f"Naive Peeking observed peak:\n0.0% across tested K ({num_seeds} {seed_word})",
            xy=(anchor_x, 0.0),
            xytext=(text_x, min(2.4, y_top * 0.25)),
            fontsize=8.5,
            fontweight="bold",
            color=_SLATE,
            arrowprops={"arrowstyle": "->", "color": _SLATE, "lw": 1.2},
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": _SLATE,
                "alpha": 0.96,
            },
            zorder=6,
        )

    if x_left_data <= tol_pct <= x_right_data:
        label_pad = max(0.15, 0.018 * x_span)
        ax.text(
            tol_pct - label_pad,
            y_top * 0.93,
            f"Acceptable (K <= {k_accept_max})",
            ha="right",
            fontsize=8.3,
            fontweight="bold",
            color=_TEAL,
        )
        ax.text(
            tol_pct + label_pad,
            y_top * 0.93,
            f"Unacceptable (K >= {k_accept_max + 1})",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color=_CRIMSON,
        )

    ax.set_xlim(x_left_data - 0.02 * x_span, x_right_data + 0.03 * x_span)
    ax.set_ylim(-0.5, y_top)
    ax.set_xlabel("True Population Regression Rate K / N (%)", fontsize=9.8, color=_CHARCOAL)
    ax.set_ylabel("Decision Error Rate (%)", fontsize=9.8, color=_CHARCOAL)
    title_head = (
        "Decision Error Rate: Naive Peeking Inflation vs. Exact Guardrails"
        if peak_val > ceiling_pct
        else "Decision Error Rate: Uncorrected Naive Peeking vs. Exact Guardrails"
    )
    ax.set_title(
        f"{title_head}\n"
        f"({data_source} Permutations [{num_seeds} {seed_word}/K] + EXACT DP Bounds, N={pop})",
        fontsize=11.2,
        fontweight="bold",
        color=_CHARCOAL,
        pad=10,
    )
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=8.0,
        loc="upper left",
        bbox_to_anchor=(0.01, 0.88),
    )

    if peak_val > ceiling_pct:
        naive_obs = (
            f"Observed Naive Peeking peak = {peak_val:.1f}% at K={peak_k} "
            f"(exceeds {ceiling_pct:.1f}% ceiling across {num_seeds} {seed_word}/K)"
        )
    else:
        naive_obs = (
            f"Observed Naive Peeking peak = {peak_val:.1f}% across {num_seeds} {seed_word}/K "
            f"(uncorrected; finite-seed sample did not exceed {ceiling_pct:.1f}%)"
        )

    exact_cmp = "<=" if max_guarded_exact_pct <= ceiling_pct + 1e-9 else ">"
    fig.text(
        0.5,
        0.01,
        f"Source: {data_source} frozen populations (N={pop}, tolerance={tol_str}, "
        f"boundary K={k_accept_max}/{k_accept_max + 1}) with EXACT DP bounds. "
        f"{naive_obs}; exact DP guarded peak = {max_guarded_exact_pct:.2f}% {exact_cmp} {ceiling_pct:.1f}%.",
        ha="center",
        fontsize=8.1,
        color=_SLATE,
    )
    fig.subplots_adjust(top=0.86, bottom=0.17)
    return fig


def plot_naive_vs_sequential(
    output_path: str | Path,
    *,
    baseline_results: Mapping[str, Any] | None = None,
    dpi: int = 200,
) -> Path:
    """Generate ``naive_vs_sequential.png`` comparing Naive Peeking vs exact guardrails."""
    fig = _build_naive_vs_sequential_figure(baseline_results=baseline_results)
    return _save_figure(fig, Path(output_path), dpi=dpi)


def _build_agent_trajectory_figure(
    *,
    run_result: Mapping[str, Any] | None = None,
    baseline_results: Mapping[str, Any] | None = None,
    seed: int = DEFAULT_DEMO_SEED,
    call_budget: int | None = None,
    population_size: int | None = None,
    demo_generation_seed: int | None = None,
    checkpoints: Sequence[int] | None = None,
    tier_alpha_allocations: Mapping[str, Sequence[float]] | None = None,
    tolerance: float | None = None,
    global_alpha: float | None = None,
    tier_order: Sequence[str] | None = None,
    health_check_size: int | None = None,
) -> Figure:
    """Construct the ``agent_trajectory.png`` Figure from a guarded agent run."""
    pool_truth: Mapping[str, Mapping[str, Any]] | None = None
    exp_cfg = (
        baseline_results.get("experiment_config", {})
        if isinstance(baseline_results, Mapping)
        else {}
    )

    if run_result is None:
        resolved_pop = (
            int(population_size)
            if population_size is not None
            else int(exp_cfg.get("population_size", DEFAULT_DEMO_POPULATION))
        )
        resolved_gen_seed = (
            int(demo_generation_seed)
            if demo_generation_seed is not None
            else int(exp_cfg.get("demo_generation_seed", DEFAULT_DEMO_SEED))
        )
        resolved_cps = (
            list(checkpoints)
            if checkpoints is not None
            else list(exp_cfg.get("checkpoints", DEFAULT_CHECKPOINTS))
        )
        resolved_tier_order = (
            tuple(tier_order)
            if tier_order is not None
            else tuple(exp_cfg.get("tier_order", DEFAULT_TIER_ORDER))
        )
        if tier_alpha_allocations is not None:
            resolved_multi_alphas = {
                tid: tuple(tier_alpha_allocations[tid]) for tid in resolved_tier_order
            }
        elif "multi_tier_alphas" in exp_cfg:
            resolved_multi_alphas = {
                tid: tuple(exp_cfg["multi_tier_alphas"][tid])
                for tid in resolved_tier_order
            }
        else:
            resolved_multi_alphas = {
                tid: tuple(DEFAULT_MULTI_TIER_ALPHAS[tid])
                for tid in resolved_tier_order
            }
        resolved_tol = (
            float(tolerance)
            if tolerance is not None
            else float(exp_cfg.get("tolerance", DEFAULT_TOLERANCE))
        )
        resolved_global_alpha = (
            float(global_alpha)
            if global_alpha is not None
            else float(exp_cfg.get("global_alpha", DEFAULT_GLOBAL_ALPHA))
        )
        resolved_budget = (
            int(call_budget)
            if call_budget is not None
            else int(exp_cfg.get("multi_tier_call_budget", DEFAULT_MULTI_TIER_BUDGET))
        )
        resolved_hc = (
            int(health_check_size)
            if health_check_size is not None
            else int(exp_cfg.get("health_check_size", DEFAULT_HEALTH_CHECK_SIZE))
        )
        resolved_base_acc = float(
            exp_cfg.get("baseline_accuracy", DEFAULT_DEMO_BASELINE_ACCURACY)
        )
        preset_reg = exp_cfg.get("preset_regression_rates")
        preset_rec = exp_cfg.get("preset_recovery_rates")
        if preset_reg is not None and set(resolved_tier_order) <= set(preset_reg.keys()):
            tier_reg_rates = {tid: float(preset_reg[tid]) for tid in resolved_tier_order}
        else:
            tier_reg_rates = None
        if preset_rec is not None and set(resolved_tier_order) <= set(preset_rec.keys()):
            tier_rec_rates = {tid: float(preset_rec[tid]) for tid in resolved_tier_order}
        else:
            tier_rec_rates = None

        records = generate_synthetic_frozen_records(
            population_size=resolved_pop,
            seed=resolved_gen_seed,
            tier_regression_rates=tier_reg_rates,
            tier_recovery_rates=tier_rec_rates,
            baseline_accuracy=resolved_base_acc,
        )
        session_hc_kwargs: dict[str, Any] = (
            {"health_check_sample_size": resolved_hc} if resolved_hc > 0 else {}
        )
        data_source = (
            str(baseline_results.get("data_source", SYNTHETIC_DATA_SOURCE))
            if isinstance(baseline_results, Mapping)
            else SYNTHETIC_DATA_SOURCE
        )
        session = AuditSession(
            records,
            tier_checkpoints=resolved_cps,
            tier_alpha_allocations=resolved_multi_alphas,
            tolerance=resolved_tol,
            global_alpha=resolved_global_alpha,
            call_budget=resolved_budget,
            seed=seed,
            data_source=data_source,
            tier_order=resolved_tier_order,
            **session_hc_kwargs,
        )
        run_result = run_agent(
            RulePolicy(health_check_size=resolved_hc, inspect_limit=5),
            session,
        )
        pool_truth = session.offline_population_truth()

    report = run_result["report"]
    if not isinstance(report, Mapping):
        raise ValueError("Agent run_result must contain a finalized report to plot trajectory.")

    meta = report["session_metadata"]
    tol = float(meta["tolerance"])
    tol_pct = tol * 100.0
    tol_str = _fmt_pct(tol)
    tiers_report = report["tiers"]
    tier_order_list = list(meta["tier_order"])
    budget_limit = int(report["call_accounting"]["budget_limit"])
    alpha_ledger = report["alpha_ledger"]
    data_source = str(meta["data_source"])

    if pool_truth is None and isinstance(baseline_results, Mapping):
        cand_truth = baseline_results.get("synthetic_population_truth")
        if (
            isinstance(cand_truth, Mapping)
            and all(tid in cand_truth for tid in tier_order_list)
            and all(
                int(cand_truth[tid].get("population_size", -1)) == int(meta["population_size"])
                for tid in tier_order_list
            )
            and str(baseline_results.get("data_source", "")) == data_source
        ):
            pool_truth = cand_truth

    fig = Figure(figsize=(11.8, 4.9), facecolor="white")
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)
    _style_axis(ax1)
    _style_axis(ax2)

    # Panel A: Per-tier checkpoint trajectory (n vs observed regression rate k/n %)
    known_colors = {
        "256px": _TEAL,
        "128px": _NAVY,
        "96px": _CRIMSON,
    }
    decision_markers = {
        "PASS": ("o", _TEAL),
        "FAIL": ("X", _CRIMSON),
        "INCONCLUSIVE": ("^", _AMBER),
        "CONTINUE": ("D", _SLATE),
    }

    ax1.axhline(
        tol_pct,
        color=_CRIMSON,
        linestyle="--",
        linewidth=1.3,
        label=f"Tolerance threshold ({tol_str})",
        zorder=2,
    )

    max_rate_pct = tol_pct + 2.0
    all_ns: list[int] = []
    fallback_cps = list(tiers_report[tier_order_list[0]]["checkpoints"])
    max_configured_cp = max(
        (max(tiers_report[tid]["checkpoints"]) for tid in tier_order_list),
        default=fallback_cps[-1],
    )
    for idx, tid in enumerate(tier_order_list):
        t_info = tiers_report[tid]
        cps = t_info["checkpoints_trajectory"]
        color = known_colors.get(tid, _TIER_FALLBACK_COLORS[idx % len(_TIER_FALLBACK_COLORS)])
        if not cps:
            ax1.plot(
                [],
                [],
                color=color,
                linestyle=":",
                linewidth=1.6,
                label=f"{tid} -> {t_info['decision']} ({t_info['stopped_reason']})",
            )
            continue
        ns = [int(c["n"]) for c in cps]
        rates = [float(c["sample_regression_rate"]) * 100.0 for c in cps]
        all_ns.extend(ns)
        max_rate_pct = max(max_rate_pct, max(rates) + 2.5)

        ax1.plot(
            ns,
            rates,
            color=color,
            linewidth=2.0,
            alpha=0.88,
            label=f"{tid} -> {t_info['decision']} (n={t_info['n_sampled']}, k={t_info['k_observed']})",
            zorder=3,
        )
        for cp in cps:
            dec = str(cp["decision"])
            n_val = int(cp["n"])
            k_val = int(cp["k"])
            r_val = float(cp["sample_regression_rate"]) * 100.0
            marker, m_color = decision_markers.get(dec, ("o", color))
            face = "white" if dec == "CONTINUE" else m_color
            ax1.scatter(
                [n_val],
                [r_val],
                marker=marker,
                s=72 if dec != "CONTINUE" else 52,
                facecolor=face,
                edgecolor=m_color,
                linewidth=1.6,
                zorder=5,
            )
            is_last_cp = cp is cps[-1]
            ha = "right" if is_last_cp and n_val >= max_configured_cp * 0.9 else "center"
            dx = -max(2.0, max_configured_cp * 0.02) if ha == "right" else 0.0
            dy = -0.78 if idx == 0 else (0.45 if not is_last_cp else 0.50)
            ax1.annotate(
                f"{tid}: k={k_val}/{n_val}\n({dec})",
                xy=(n_val, r_val),
                xytext=(n_val + dx, max(0.25, r_val + dy)),
                ha=ha,
                fontsize=7.6,
                color=color,
                fontweight="bold" if dec != "CONTINUE" else "normal",
            )

    tick_ns = sorted(set(all_ns)) if all_ns else sorted(set(fallback_cps))
    cp_span = max(tick_ns[-1] - tick_ns[0], max(tick_ns[-1] * 0.4, 20))
    x_min = max(0.0, tick_ns[0] - cp_span * 0.22)
    x_max = tick_ns[-1] + cp_span * 0.18
    ax1.set_xlim(x_min, x_max)
    ax1.set_ylim(-0.3, max(max_rate_pct + 1.0, tol_pct + 2.6))
    ax1.set_xticks(tick_ns)
    ax1.set_xlabel("Checkpoint Sample Size n", fontsize=9.5, color=_CHARCOAL)
    ax1.set_ylabel("Observed Regression Rate k / n (%)", fontsize=9.5, color=_CHARCOAL)
    ax1.set_title(
        "Checkpoint Trajectory: n, k, and Immutable Decisions",
        fontsize=10.5,
        fontweight="bold",
        color=_CHARCOAL,
        pad=8,
    )
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0, loc="upper right")

    # Panel B: Tool-by-tool cumulative budget used, baseline-A cache hits, and alpha spent
    events = report["trajectory"]
    steps = np.arange(1, len(events) + 1)
    budget_used_series = [int(ev["budget_used"]) for ev in events]
    cache_hits_series = [int(ev["cache_hits"]) for ev in events]
    alpha_spent_series = [float(ev["global_alpha_spent"]) for ev in events]

    short_dec = {
        "PASS": "PASS",
        "FAIL": "FAIL",
        "CONTINUE": "CONT",
        "INCONCLUSIVE": "INC",
    }
    short_labels: list[str] = []
    for ev in events:
        act = str(ev["action"])
        tid = str(ev.get("tier_id") or "").replace("px", "")
        det = ev.get("details", {})
        if act == "run_health_check":
            short_labels.append(f"hc({det.get('sample_size')})")
        elif act == "sample_next_checkpoint":
            short_labels.append(f"s:{tid}({det.get('n_sampled')})")
        elif act == "evaluate_checkpoint":
            d_tag = short_dec.get(str(det.get("decision")), str(det.get("decision")))
            short_labels.append(f"e:{tid}->{d_tag}")
        elif act == "inspect_regressions":
            short_labels.append(f"insp:{tid}")
        elif act == "finalize_audit":
            short_labels.append("finalize")
        else:
            short_labels.append(act)

    ax2.step(
        steps,
        budget_used_series,
        where="post",
        color=_NAVY,
        linewidth=2.2,
        marker="o",
        markersize=4.5,
        label="Uncached API calls used",
        zorder=4,
    )
    ax2.step(
        steps,
        cache_hits_series,
        where="post",
        color=_TEAL,
        linewidth=1.8,
        linestyle="--",
        marker="s",
        markersize=4.0,
        label="Baseline-A cache hits (free)",
        zorder=3,
    )
    ax2.axhline(
        budget_limit,
        color=_CRIMSON,
        linestyle=":",
        linewidth=1.4,
        label=f"Hard budget ceiling ({budget_limit})",
        zorder=2,
    )

    ax2_alpha = ax2.twinx()
    ax2_alpha.spines["top"].set_visible(False)
    ax2_alpha.spines["right"].set_color(_AMBER)
    ax2_alpha.plot(
        steps,
        alpha_spent_series,
        color=_AMBER,
        linewidth=1.7,
        linestyle="-.",
        marker="^",
        markersize=4.0,
        label="Global alpha spent",
        zorder=3,
    )
    global_alpha_val = float(alpha_ledger["global_alpha"])
    ax2_alpha.set_ylim(0.0, global_alpha_val * 1.15)
    ax2_alpha.set_ylabel("Cumulative Global Alpha Spent", fontsize=9.0, color=_AMBER)
    ax2_alpha.tick_params(axis="y", colors=_AMBER, labelsize=8.5)

    ax2.set_xticks(steps)
    ax2.set_xticklabels(short_labels, rotation=40, ha="right", fontsize=7.6)
    y2_max = max(budget_limit, max(budget_used_series, default=0), max(cache_hits_series, default=0), 10)
    ax2.set_ylim(0, y2_max * 1.14)
    ax2.set_xlabel("Guarded Session Event Step", fontsize=9.5, color=_CHARCOAL, labelpad=6)
    ax2.set_ylabel("Cumulative Calls / Cache Hits", fontsize=9.5, color=_CHARCOAL)
    ax2.set_title(
        f"Budget & Alpha Ledger ({run_result['policy_name']})\n"
        f"Used={report['call_accounting']['budget_used']}/{budget_limit}, "
        f"Cache Hits={report['call_accounting']['cache_hits']}, "
        f"Alpha={alpha_ledger['total_spent']:.5f}/{_fmt_alpha(global_alpha_val)}",
        fontsize=10.0,
        fontweight="bold",
        color=_CHARCOAL,
        pad=8,
    )

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_alpha.get_legend_handles_labels()
    ax2.legend(
        lines_1 + lines_2,
        labels_1 + labels_2,
        frameon=True,
        facecolor="white",
        edgecolor="#CBD5E1",
        fontsize=7.6,
        loc="upper left",
    )

    fig.suptitle(
        f"Guarded Multi-Tier Agent Audit Trajectory "
        f"({data_source}, N={meta['population_size']}, seed={meta['seed']})",
        fontsize=12,
        fontweight="bold",
        color=_CHARCOAL,
        y=0.98,
    )

    n_tiers = len(tier_order_list)
    if pool_truth is not None:
        pool_summary = ", ".join(
            f"{tid}={_fmt_pct(float(pool_truth[tid]['true_regression_rate']))}"
            for tid in tier_order_list
        )
    else:
        pool_summary = ", ".join(
            f"{tid}={tiers_report[tid]['decision']}" for tid in tier_order_list
        )

    fig.text(
        0.5,
        0.01,
        f"Source: {data_source} {n_tiers}-tier pool ({pool_summary}; "
        f"budget={budget_limit}, recommended safe tier={report['recommended_most_aggressive_safe_tier']}). "
        "Verdicts are written solely by the deterministic hypergeometric engine.",
        ha="center",
        fontsize=8.1,
        color=_SLATE,
    )
    fig.subplots_adjust(top=0.80, bottom=0.25, wspace=0.28)
    return fig


def plot_agent_trajectory(
    output_path: str | Path,
    *,
    run_result: Mapping[str, Any] | None = None,
    baseline_results: Mapping[str, Any] | None = None,
    seed: int = DEFAULT_DEMO_SEED,
    call_budget: int | None = None,
    population_size: int | None = None,
    demo_generation_seed: int | None = None,
    checkpoints: Sequence[int] | None = None,
    tier_alpha_allocations: Mapping[str, Sequence[float]] | None = None,
    tolerance: float | None = None,
    global_alpha: float | None = None,
    tier_order: Sequence[str] | None = None,
    health_check_size: int | None = None,
    dpi: int = 200,
) -> Path:
    """Generate ``agent_trajectory.png`` from a complete guarded multi-tier run."""
    fig = _build_agent_trajectory_figure(
        run_result=run_result,
        baseline_results=baseline_results,
        seed=seed,
        call_budget=call_budget,
        population_size=population_size,
        demo_generation_seed=demo_generation_seed,
        checkpoints=checkpoints,
        tier_alpha_allocations=tier_alpha_allocations,
        tolerance=tolerance,
        global_alpha=global_alpha,
        tier_order=tier_order,
        health_check_size=health_check_size,
    )
    return _save_figure(fig, Path(output_path), dpi=dpi)


def generate_all_figures(
    output_dir: str | Path = "assets",
    *,
    baseline_results: Mapping[str, Any] | None = None,
    demo_run_result: Mapping[str, Any] | None = None,
    demo_seed: int = DEFAULT_DEMO_SEED,
    dpi: int = 200,
) -> dict[str, str]:
    """Generate all 4 VisProbe figures into ``output_dir`` and return file paths."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if baseline_results is None:
        baseline_results = run_synthetic_baselines(num_seeds=100, boundary_seeds=300)

    cfg = baseline_results["experiment_config"]
    pop = int(cfg["population_size"])
    cps = list(cfg["checkpoints"])
    single_alphas = list(cfg["single_tier_alphas"])
    multi_alphas = cfg["multi_tier_alphas"]
    tier_order = list(cfg["tier_order"])
    tol = float(cfg["tolerance"])
    g_alpha = float(cfg["global_alpha"])
    core_tier, outer_tier, core_label, outer_label = _derive_tier_labels(
        tier_order, multi_alphas
    )

    paths = {
        "decision_probabilities": str(
            plot_decision_probabilities(
                out_dir / "decision_probabilities.png",
                population_size=pop,
                checkpoints=cps,
                single_tier_alphas=single_alphas,
                core_tier_alphas=multi_alphas[core_tier],
                outer_tier_alphas=multi_alphas[outer_tier],
                tolerance=tol,
                global_alpha=g_alpha,
                core_tier_label=core_label,
                outer_tier_label=outer_label,
                dpi=dpi,
            )
        ),
        "expected_sample_size": str(
            plot_expected_sample_size(
                out_dir / "expected_sample_size.png",
                baseline_results=baseline_results,
                population_size=pop,
                checkpoints=cps,
                single_tier_alphas=single_alphas,
                core_tier_alphas=multi_alphas[core_tier],
                outer_tier_alphas=multi_alphas[outer_tier],
                tolerance=tol,
                core_tier_label=core_label,
                outer_tier_label=outer_label,
                dpi=dpi,
            )
        ),
        "naive_vs_sequential": str(
            plot_naive_vs_sequential(
                out_dir / "naive_vs_sequential.png",
                baseline_results=baseline_results,
                dpi=dpi,
            )
        ),
        "agent_trajectory": str(
            plot_agent_trajectory(
                out_dir / "agent_trajectory.png",
                run_result=demo_run_result,
                baseline_results=baseline_results,
                seed=demo_seed,
                dpi=dpi,
            )
        ),
    }
    return paths
