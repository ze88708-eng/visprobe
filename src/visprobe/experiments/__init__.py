"""Synthetic baseline experiments and publication figure generators."""

from __future__ import annotations

from visprobe.experiments.baselines import (
    DEFAULT_BOUNDARY_K_VALUES,
    DEFAULT_CHECKPOINTS,
    DEFAULT_GLOBAL_ALPHA,
    DEFAULT_HEALTH_CHECK_SIZE,
    DEFAULT_MULTI_TIER_ALPHAS,
    DEFAULT_MULTI_TIER_BUDGET,
    DEFAULT_SINGLE_TIER_ALPHAS,
    DEFAULT_TIER_ORDER,
    DEFAULT_TOLERANCE,
    HONESTY_NOTE,
    run_synthetic_baselines,
)
from visprobe.experiments.figures import (
    generate_all_figures,
    plot_agent_trajectory,
    plot_decision_probabilities,
    plot_expected_sample_size,
    plot_naive_vs_sequential,
)

__all__ = [
    "DEFAULT_BOUNDARY_K_VALUES",
    "DEFAULT_CHECKPOINTS",
    "DEFAULT_GLOBAL_ALPHA",
    "DEFAULT_HEALTH_CHECK_SIZE",
    "DEFAULT_MULTI_TIER_ALPHAS",
    "DEFAULT_MULTI_TIER_BUDGET",
    "DEFAULT_SINGLE_TIER_ALPHAS",
    "DEFAULT_TIER_ORDER",
    "DEFAULT_TOLERANCE",
    "HONESTY_NOTE",
    "generate_all_figures",
    "plot_agent_trajectory",
    "plot_decision_probabilities",
    "plot_expected_sample_size",
    "plot_naive_vs_sequential",
    "run_synthetic_baselines",
]
