"""Command-line interface for VisProbe.

Subcommands:
    - ``demo``: Run offline sequential replay on deterministic SYNTHETIC data.
    - ``replay``: Run offline sequential replay on a frozen JSONL/CSV results file.
    - ``audit``: Run a live budgeted sequential audit against an OpenAI-compatible
      VLM configured via ``VISPROBE_API_KEY``, ``VISPROBE_BASE_URL``, and
      ``VISPROBE_MODEL``.
    - ``agent-demo``: Run the guarded multi-tier Agent workflow (RulePolicy or
      ScriptedAgentPolicy) on deterministic SYNTHETIC data and print the full
      tool transcript and immutable verdicts.
    - ``experiments``: Run multi-seed SYNTHETIC baseline comparisons, write
      ``results/synthetic_baselines.json``, and generate all 4 figures in
      ``assets/``.

Supports ``--version`` and ``--json`` machine-readable output using only the
Python standard library (:mod:`argparse`) plus existing package dependencies.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from visprobe import __version__
from visprobe.agent.policies import RulePolicy, ScriptedAgentPolicy
from visprobe.agent.runner import format_agent_run, run_agent
from visprobe.audit.budget import BudgetGuard
from visprobe.audit.live import DEFAULT_MIN_VALID_PARSE_RATE, run_live_audit
from visprobe.audit.replay import (
    REPLAY_SCOPE_NOTE,
    load_frozen,
    multi_seed_replay,
    replay_audit,
)
from visprobe.audit.session import AuditSession
from visprobe.clients.cache import SQLiteCache
from visprobe.clients.vlm import (
    ENV_API_KEY,
    ENV_BASE_URL,
    ENV_MODEL,
    OpenAICompatibleClient,
    VLMClientError,
    check_vlm_env,
)
from visprobe.datasets.pope import load_manifest
from visprobe.demo_data import (
    DEFAULT_DEMO_POPULATION,
    DEFAULT_DEMO_REGRESSION_RATES,
    DEFAULT_DEMO_SEED,
    SYNTHETIC_DATA_SOURCE,
    SYNTHETIC_NOTICE,
    generate_synthetic_frozen_records,
)
from visprobe.experiments.baselines import (
    DEFAULT_CHECKPOINTS as _EXP_DEFAULT_CHECKPOINTS,
    DEFAULT_GLOBAL_ALPHA as _EXP_DEFAULT_GLOBAL_ALPHA,
    DEFAULT_HEALTH_CHECK_SIZE as _EXP_DEFAULT_HEALTH_CHECK_SIZE,
    DEFAULT_MULTI_TIER_ALPHAS as _EXP_DEFAULT_MULTI_TIER_ALPHAS,
    DEFAULT_MULTI_TIER_BUDGET as _EXP_DEFAULT_BUDGET,
    DEFAULT_TIER_ORDER as _EXP_DEFAULT_TIER_ORDER,
    DEFAULT_TOLERANCE as _EXP_DEFAULT_TOLERANCE,
    run_synthetic_baselines,
)
from visprobe.stats.sequential import AuditConfig
from visprobe.vision.degradation import DEFAULT_STANDARD_SIZE, PREPROCESS_VERSION

_DEFAULT_CHECKPOINTS: tuple[int, ...] = (100, 150, 200)
_DEFAULT_ALPHAS: tuple[float, ...] = (0.010, 0.015, 0.025)
_DEFAULT_TOLERANCE: float = 0.05
_DEFAULT_ALPHA_BUDGET: float = 0.05
_DEFAULT_BUDGET_LIMIT: int = 600
_DEFAULT_CACHE_PATH: str = ".cache/visprobe_cache.sqlite"


def _parse_int_list(raw: str, name: str) -> list[int]:
    """Parse a comma-separated string of integers."""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"{name} must contain at least one integer.")
    values: list[int] = []
    for part in parts:
        try:
            values.append(int(part))
        except ValueError as exc:
            raise ValueError(f"Invalid integer {part!r} in {name}.") from exc
    return values


def _parse_float_list(raw: str, name: str) -> list[float]:
    """Parse a comma-separated string of floats."""
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"{name} must contain at least one float.")
    values: list[float] = []
    for part in parts:
        try:
            values.append(float(part))
        except ValueError as exc:
            raise ValueError(f"Invalid float {part!r} in {name}.") from exc
    return values


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and reject embedded API credentials.

    Args:
        path: Path to a YAML configuration file (e.g., ``configs/example.yaml``).

    Returns:
        Parsed dictionary from the YAML document.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the YAML root is not a mapping or contains forbidden
            credential fields such as ``api_key``.
    """
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"Config file {cfg_path} must contain a YAML mapping at top level.")

    client_section = raw.get("client")
    if isinstance(client_section, Mapping):
        for forbidden in ("api_key", "apikey", "authorization", "token", "secret"):
            if forbidden in {str(k).lower() for k in client_section.keys()}:
                raise ValueError(
                    f"Refusing to load credential field from {cfg_path}; set "
                    f"{ENV_API_KEY} via environment variable instead."
                )
    return dict(raw)


def _resolve_audit_config(
    *,
    actual_population_size: int,
    population_size_arg: int | None = None,
    checkpoints_arg: str | None,
    alphas_arg: str | None,
    tolerance_arg: float | None,
    alpha_budget_arg: float | None,
    yaml_cfg: Mapping[str, Any],
    source_label: str = "input",
) -> AuditConfig:
    """Resolve CLI overrides and YAML defaults into a validated :class:`AuditConfig`.

    When ``population_size`` is explicitly configured (via ``--population-size``
    or YAML ``audit.population_size``), it MUST exactly match
    ``actual_population_size``; otherwise ``actual_population_size`` is inferred.
    """
    audit_section = yaml_cfg.get("audit")
    if audit_section is not None and not isinstance(audit_section, Mapping):
        raise ValueError("Config section 'audit' must be a YAML mapping.")
    audit_map = audit_section if isinstance(audit_section, Mapping) else {}

    configured_pop: int | None = None
    if population_size_arg is not None:
        if isinstance(population_size_arg, bool) or not isinstance(population_size_arg, int):
            raise ValueError("--population-size must be an integer.")
        configured_pop = population_size_arg
    elif "population_size" in audit_map and audit_map["population_size"] is not None:
        raw_pop = audit_map["population_size"]
        if isinstance(raw_pop, bool) or not isinstance(raw_pop, int):
            raise ValueError(
                f"audit.population_size must be an integer, got {type(raw_pop).__name__}."
            )
        configured_pop = raw_pop

    if configured_pop is not None:
        if configured_pop < 1:
            raise ValueError(
                f"Configured population_size must be >= 1, got {configured_pop}."
            )
        if configured_pop != actual_population_size:
            raise ValueError(
                f"Configured population_size ({configured_pop}) does not match "
                f"actual {source_label} population size ({actual_population_size})."
            )
        population_size = configured_pop
    else:
        population_size = actual_population_size

    if checkpoints_arg is not None:
        checkpoints = _parse_int_list(checkpoints_arg, "--checkpoints")
    elif "checkpoints" in audit_map:
        checkpoints = [int(x) for x in audit_map["checkpoints"]]
    else:
        checkpoints = list(_DEFAULT_CHECKPOINTS)

    if alphas_arg is not None:
        alphas = _parse_float_list(alphas_arg, "--alphas")
    elif "single_tier_alpha_allocations" in audit_map:
        alphas = [float(x) for x in audit_map["single_tier_alpha_allocations"]]
    else:
        alphas = list(_DEFAULT_ALPHAS)

    if tolerance_arg is not None:
        tolerance = float(tolerance_arg)
    elif "tolerance" in audit_map:
        tolerance = float(audit_map["tolerance"])
    else:
        tolerance = _DEFAULT_TOLERANCE

    if alpha_budget_arg is not None:
        alpha_budget = float(alpha_budget_arg)
    elif "global_alpha" in audit_map:
        alpha_budget = float(audit_map["global_alpha"])
    else:
        alpha_budget = _DEFAULT_ALPHA_BUDGET

    return AuditConfig(
        population_size=population_size,
        checkpoints=checkpoints,
        alpha_allocations=alphas,
        tolerance=tolerance,
        alpha_budget=alpha_budget,
    )


def _format_single_replay(report: Mapping[str, Any]) -> str:
    """Render a human-readable summary for a single-seed replay report."""
    tm = report["transition_matrix"]
    truth = report["population_truth"]
    calls = report["call_estimate"]
    lines = [
        f"Tier: {report['tier']} | Seed: {report['seed']} | Decision: {report['decision']}",
        (
            f"  Stopped at n={report['n_stopped']}/{truth['population_size']} "
            f"(k={report['k_stopped']}, observed regression rate={report['regression_rate']:.4f})"
        ),
        (
            f"  Frozen pool truth: K={truth['true_regressions_K']}/{truth['population_size']} "
            f"({truth['true_regression_rate']:.4f}, acceptable={truth['is_acceptable']})"
        ),
        (
            f"  Observed rates at stop: Acc(A)={report['accuracy_a']:.4f}, "
            f"Acc(B)={report['accuracy_b']:.4f}, "
            f"R_harm={report['regression_rate']:.4f}, "
            f"R_recovery={report['recovery_rate']:.4f}"
        ),
        (
            "  Transition matrix (observed): "
            f"1->1={tm['a1_b1_both_correct']}, "
            f"1->0(harm)={tm['a1_b0_regression']}, "
            f"0->1(recovery)={tm['a0_b1_recovery']}, "
            f"0->0={tm['a0_b0_both_wrong']}"
        ),
        (
            f"  Estimated calls: {calls['calls_without_baseline_cache']} (no A cache) / "
            f"{calls['calls_with_baseline_cache']} (with A cache) vs "
            f"{calls['full_census_calls']} full census"
        ),
        "  Checkpoints:",
    ]
    for cp in report["checkpoints_trajectory"]:
        lines.append(
            f"    [cp {cp['checkpoint_index']}] n={cp['n']} k={cp['k']} "
            f"p_pass={cp['p_value_pass']:.5f} p_fail={cp['p_value_fail']:.5f} "
            f"alpha/2={cp['alpha_threshold']:.5f} -> {cp['decision']}"
        )
    return "\n".join(lines)


def _format_multi_replay(summary: Mapping[str, Any]) -> str:
    """Render a human-readable summary for a multi-seed replay report."""
    rates = summary["decision_rates"]
    truth = summary["population_truth"]
    lines = [
        f"Tier: {summary['tier']} | Runs: {summary['num_runs']} permutations",
        (
            f"  Frozen pool truth: K={truth['true_regressions_K']}/{truth['population_size']} "
            f"({truth['true_regression_rate']:.4f}, acceptable={truth['is_acceptable']})"
        ),
        (
            f"  Decision rates: PASS={rates['PASS']:.3f}, "
            f"FAIL={rates['FAIL']:.3f}, INCONCLUSIVE={rates['INCONCLUSIVE']:.3f} "
            f"(conclusive={summary['conclusive_rate']:.3f}, "
            f"error={summary['decision_error_rate']:.4f})"
        ),
        (
            f"  Stopping n: mean={summary['mean_n']:.2f}, P90={summary['p90_n']:.2f}, "
            f"range=[{summary['min_n']}, {summary['max_n']}]"
        ),
        (
            f"  Mean calls: {summary['mean_calls_without_baseline_cache']:.1f} (no A cache) / "
            f"{summary['mean_calls_with_baseline_cache']:.1f} (with A cache)"
        ),
    ]
    return "\n".join(lines)


def _format_live_audit(report: Mapping[str, Any]) -> str:
    """Render a human-readable summary for a live audit report."""
    tm = report["transition_matrix"]
    inv = report["invalid_responses"]
    budget = report["budget"]
    qa = report.get("query_accounting", {})
    gate = report.get("data_quality_gate", {})
    valid_rate = inv.get("valid_parse_rate")
    valid_rate_str = f"{valid_rate:.4f}" if isinstance(valid_rate, (int, float)) else "N/A"

    lines = [
        (
            f"VisProbe Live Audit | Model: {report['model_id']} "
            f"| Deployment: {report.get('deployment_id', 'n/a')} "
            f"| Tier: {report['tier']}"
        ),
        (
            f"  Decision: {report['decision']} "
            f"(reason={report['stopped_reason']}, evaluated={report['n_evaluated']})"
        ),
    ]
    if gate.get("reason"):
        lines.append(f"  Data quality gate: {gate['reason']}")
    if report["n_evaluated"] > 0:
        lines.append(
            f"  Observed rates: Acc(A)={report['accuracy_a']:.4f}, "
            f"Acc(B)={report['accuracy_b']:.4f}, "
            f"R_harm={report['regression_rate']:.4f}, "
            f"R_recovery={report['recovery_rate']:.4f}"
        )
    lines.extend(
        [
            (
                "  Transition matrix: "
                f"1->1={tm['a1_b1_both_correct']}, "
                f"1->0(harm)={tm['a1_b0_regression']}, "
                f"0->1(recovery)={tm['a0_b1_recovery']}, "
                f"0->0={tm['a0_b0_both_wrong']}"
            ),
            (
                f"  Invalid parses: total={inv['invalid_total']} "
                f"(A={inv['invalid_a']}, B={inv['invalid_b']}, "
                f"valid_rate={valid_rate_str}, policy={inv.get('scoring_policy', 'invalid_as_incorrect')})"
            ),
            (
                f"  Budget: used={budget['used']}/{budget['limit']} "
                f"(remaining={budget['remaining']}, "
                f"logical_queries={qa.get('logical_queries', 0)}, "
                f"http_attempts={qa.get('http_attempts', budget['used'])}, "
                f"cache_hits={qa.get('cache_hits', budget['cache_hits'])})"
            ),
        ]
    )
    return "\n".join(lines)


def _handle_demo(args: argparse.Namespace, *, as_json: bool) -> int:
    """Execute the ``demo`` subcommand using deterministic SYNTHETIC data."""
    if args.num_seeds < 1:
        print("Error: --num-seeds must be >= 1.", file=sys.stderr)
        return 2

    records = generate_synthetic_frozen_records(
        population_size=DEFAULT_DEMO_POPULATION,
        seed=DEFAULT_DEMO_SEED,
    )
    config = _resolve_audit_config(
        actual_population_size=DEFAULT_DEMO_POPULATION,
        population_size_arg=None,
        checkpoints_arg=args.checkpoints,
        alphas_arg=args.alphas,
        tolerance_arg=args.tolerance,
        alpha_budget_arg=args.alpha_budget,
        yaml_cfg={},
        source_label="synthetic demo",
    )

    tiers = (
        list(DEFAULT_DEMO_REGRESSION_RATES.keys())
        if args.tier == "all"
        else [args.tier]
    )

    tier_reports: dict[str, Any] = {}
    for tier in tiers:
        if args.num_seeds == 1:
            tier_reports[tier] = replay_audit(records, tier=tier, config=config, seed=args.seed)
        else:
            tier_reports[tier] = multi_seed_replay(
                records,
                tier=tier,
                config=config,
                seeds=args.num_seeds,
                base_seed=args.seed,
            )

    payload: dict[str, Any] = {
        "command": "demo",
        "data_source": SYNTHETIC_DATA_SOURCE,
        "synthetic_notice": SYNTHETIC_NOTICE,
        "demo_generation_seed": DEFAULT_DEMO_SEED,
        "replay_seed": args.seed,
        "num_seeds": args.num_seeds,
        "replay_scope_note": REPLAY_SCOPE_NOTE,
        "results": tier_reports,
    }

    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print(f"=== VisProbe Demo [{SYNTHETIC_DATA_SOURCE}] ===")
        print(f"Notice: {SYNTHETIC_NOTICE}")
        print(f"Scope:  {REPLAY_SCOPE_NOTE}")
        print()
        for tier, rep in tier_reports.items():
            if args.num_seeds == 1:
                print(_format_single_replay(rep))
            else:
                print(_format_multi_replay(rep))
            print()
    return 0


def _handle_replay(args: argparse.Namespace, *, as_json: bool) -> int:
    """Execute the ``replay`` subcommand on a frozen JSONL or CSV table."""
    if args.num_seeds < 1:
        print("Error: --num-seeds must be >= 1.", file=sys.stderr)
        return 2

    yaml_cfg = load_yaml_config(args.config) if args.config else {}
    records = load_frozen(args.input)
    tier_count = sum(1 for rec in records if rec.tier == args.tier)
    if tier_count == 0:
        available = sorted({rec.tier for rec in records})
        raise ValueError(
            f"No records found for tier {args.tier!r} in {args.input}. "
            f"Available tiers: {available}."
        )

    config = _resolve_audit_config(
        actual_population_size=tier_count,
        population_size_arg=args.population_size,
        checkpoints_arg=args.checkpoints,
        alphas_arg=args.alphas,
        tolerance_arg=args.tolerance,
        alpha_budget_arg=args.alpha_budget,
        yaml_cfg=yaml_cfg,
        source_label=f"tier {args.tier!r}",
    )

    if args.num_seeds == 1:
        report = replay_audit(records, tier=args.tier, config=config, seed=args.seed)
        if as_json:
            print(json.dumps(report, indent=2, ensure_ascii=True))
        else:
            print("=== VisProbe Offline Replay ===")
            print(f"Input: {args.input}")
            print(f"Scope: {REPLAY_SCOPE_NOTE}")
            print()
            print(_format_single_replay(report))
    else:
        summary = multi_seed_replay(
            records,
            tier=args.tier,
            config=config,
            seeds=args.num_seeds,
            base_seed=args.seed,
        )
        if as_json:
            print(json.dumps(summary, indent=2, ensure_ascii=True))
        else:
            print("=== VisProbe Multi-Seed Offline Replay ===")
            print(f"Input: {args.input}")
            print(f"Scope: {REPLAY_SCOPE_NOTE}")
            print()
            print(_format_multi_replay(summary))
    return 0


def _handle_audit(args: argparse.Namespace, *, as_json: bool) -> int:
    """Execute the ``audit`` subcommand in live VLM mode."""
    missing_env = check_vlm_env()
    if missing_env:
        missing_str = ", ".join(missing_env)
        print(
            f"Error: Missing required environment variable(s) for live audit: {missing_str}.\n"
            f"Please set {ENV_API_KEY}, {ENV_BASE_URL}, and {ENV_MODEL} in your environment "
            "before running 'visprobe audit' (or run 'visprobe demo' / 'visprobe replay' "
            "for offline zero-API-key execution).",
            file=sys.stderr,
        )
        return 2

    yaml_cfg = load_yaml_config(args.config) if args.config else {}
    manifest_path = Path(args.manifest)
    items = load_manifest(
        manifest_path,
        deduplicate_source_id=bool(args.deduplicate_source_id),
    )
    if not items:
        raise ValueError(f"Manifest {manifest_path} contains no evaluation items.")

    source_label = (
        "deduplicated manifest" if args.deduplicate_source_id else "manifest"
    )
    config = _resolve_audit_config(
        actual_population_size=len(items),
        population_size_arg=args.population_size,
        checkpoints_arg=args.checkpoints,
        alphas_arg=args.alphas,
        tolerance_arg=args.tolerance,
        alpha_budget_arg=args.alpha_budget,
        yaml_cfg=yaml_cfg,
        source_label=source_label,
    )

    audit_map = yaml_cfg.get("audit") if isinstance(yaml_cfg.get("audit"), Mapping) else {}
    vision_map = yaml_cfg.get("vision") if isinstance(yaml_cfg.get("vision"), Mapping) else {}
    budget_map = yaml_cfg.get("budget") if isinstance(yaml_cfg.get("budget"), Mapping) else {}
    client_map = yaml_cfg.get("client") if isinstance(yaml_cfg.get("client"), Mapping) else {}
    cache_map = yaml_cfg.get("cache") if isinstance(yaml_cfg.get("cache"), Mapping) else {}

    standard_size = (
        int(args.standard_size)
        if args.standard_size is not None
        else int(vision_map.get("standard_size", DEFAULT_STANDARD_SIZE))
    )
    preprocess_version = str(vision_map.get("preprocess_version", PREPROCESS_VERSION))
    budget_limit = (
        int(args.budget)
        if args.budget is not None
        else int(budget_map.get("max_api_calls", _DEFAULT_BUDGET_LIMIT))
    )
    cache_path = (
        args.cache
        if args.cache is not None
        else str(cache_map.get("sqlite_path", _DEFAULT_CACHE_PATH))
    )
    min_valid_parse_rate = (
        float(args.min_valid_parse_rate)
        if args.min_valid_parse_rate is not None
        else float(audit_map.get("min_valid_parse_rate", DEFAULT_MIN_VALID_PARSE_RATE))
    )

    deployment_id_cfg = client_map.get("deployment_id")
    client = OpenAICompatibleClient(
        deployment_id=str(deployment_id_cfg) if deployment_id_cfg is not None else None,
        temperature=float(client_map.get("temperature", 0.0)),
        max_tokens=int(client_map.get("max_tokens", 16)),
        timeout_s=float(client_map.get("timeout_s", 30.0)),
        max_retries=int(client_map.get("max_retries", 2)),
        retry_backoff_s=float(client_map.get("retry_backoff_s", 0.5)),
    )
    budget = BudgetGuard(limit=budget_limit)

    with SQLiteCache(cache_path) as cache:
        report = run_live_audit(
            items,
            tier=args.tier,
            config=config,
            client=client,
            cache=cache,
            budget=budget,
            seed=args.seed,
            standard_size=standard_size,
            image_base_dir=manifest_path.parent,
            preprocess_version=preprocess_version,
            min_valid_parse_rate=min_valid_parse_rate,
        )

    if as_json:
        print(json.dumps(report, indent=2, ensure_ascii=True))
    else:
        print(_format_live_audit(report))
    return 0


def _handle_agent_demo(args: argparse.Namespace, *, as_json: bool) -> int:
    """Execute the ``agent-demo`` subcommand on deterministic SYNTHETIC data."""
    if args.health_check_size < 0:
        raise ValueError(
            f"--health-check-size must be >= 0, got {args.health_check_size}."
        )
    records = generate_synthetic_frozen_records(
        population_size=DEFAULT_DEMO_POPULATION,
        seed=DEFAULT_DEMO_SEED,
    )
    session_hc_kwargs: dict[str, Any] = (
        {"health_check_sample_size": args.health_check_size}
        if args.health_check_size > 0
        else {}
    )
    session = AuditSession(
        records,
        tier_checkpoints=_EXP_DEFAULT_CHECKPOINTS,
        tier_alpha_allocations=_EXP_DEFAULT_MULTI_TIER_ALPHAS,
        tolerance=_EXP_DEFAULT_TOLERANCE,
        global_alpha=_EXP_DEFAULT_GLOBAL_ALPHA,
        call_budget=args.budget,
        seed=args.seed,
        data_source=SYNTHETIC_DATA_SOURCE,
        tier_order=_EXP_DEFAULT_TIER_ORDER,
        **session_hc_kwargs,
    )
    if args.policy == "scripted":
        policy = ScriptedAgentPolicy(
            health_check_size=args.health_check_size,
            inspect_limit=5,
        )
    else:
        policy = RulePolicy(
            health_check_size=args.health_check_size,
            inspect_limit=5,
        )

    run_result = run_agent(policy, session)
    payload: dict[str, Any] = {
        "command": "agent-demo",
        "data_source": SYNTHETIC_DATA_SOURCE,
        "synthetic_notice": SYNTHETIC_NOTICE,
        "seed": args.seed,
        "budget": args.budget,
        **run_result,
    }

    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print(f"=== VisProbe Guarded Agent Demo [{SYNTHETIC_DATA_SOURCE}] ===")
        print(f"Notice: {SYNTHETIC_NOTICE}")
        print(f"Scope:  {REPLAY_SCOPE_NOTE}")
        print()
        print(format_agent_run(run_result))
    return 0


def _format_experiments_summary(
    results: Mapping[str, Any],
    *,
    results_path: str,
    figure_paths: Mapping[str, str],
) -> str:
    """Render a concise human-readable summary of synthetic baseline experiments."""
    cfg = results["experiment_config"]
    methods = results["multi_tier_baselines"]
    stress = results["boundary_stress_suite"]["summary"]
    lines = [
        f"=== VisProbe Synthetic Baseline Experiments [{results['data_source']}] ===",
        f"Notice: {results['synthetic_notice']}",
        (
            f"Config: N={cfg['population_size']}, tolerance={cfg['tolerance']:.2f}, "
            f"global_alpha={cfg['global_alpha']:.2f}, budget={cfg['multi_tier_call_budget']}, "
            f"multi_tier_seeds={cfg['num_seeds']}, boundary_seeds={cfg['boundary_seeds']}"
        ),
        "",
        "Multi-Tier 3-Level Summary (256px=1%, 128px=3%, 96px=8%; shared baseline-A cache):",
    ]
    for method_name, stats in methods.items():
        tier_bits = []
        for tid in cfg["tier_order"]:
            ts = stats["per_tier"][tid]
            r = ts["decision_rates"]
            tier_bits.append(
                f"{tid}[P={r['PASS']:.2f}/F={r['FAIL']:.2f}/I={r['INCONCLUSIVE']:.2f}, "
                f"n={ts['mean_n']:.1f}]"
            )
        lines.append(
            f"  - {method_name}: calls={stats['mean_total_calls']:.1f} "
            f"(P90={stats['p90_total_calls']:.1f}), "
            f"FWER={stats['family_wise_error_rate']:.4f} | " + "; ".join(tier_bits)
        )
    lines.extend(
        [
            "",
            "Boundary Stress Summary (K near 5% threshold):",
            (
                f"  - Naive Peeking peak error: {stress['naive_peeking_peak_error_rate']:.4f} "
                f"at K={stress['naive_peeking_peak_K']}"
            ),
            (
                f"  - Single-Tier Group Sequential max exact error: "
                f"{stress['single_tier_sequential_max_exact_error']:.4f} "
                f"at K={stress['single_tier_sequential_max_error_K']}"
            ),
            (
                f"  - Fixed-N Exact max exact error: "
                f"{stress['fixed_n_max_exact_error']:.4f} "
                f"at K={stress['fixed_n_max_error_K']}"
            ),
            "",
            f"Honesty Note: {results['honesty_note']}",
            f"Results JSON: {results_path}",
        ]
    )
    if figure_paths:
        lines.append("Generated Figures:")
        for fig_key, fig_path in figure_paths.items():
            lines.append(f"  - {fig_key}: {fig_path}")
    return "\n".join(lines)


def _handle_experiments(args: argparse.Namespace, *, as_json: bool) -> int:
    """Execute the ``experiments`` subcommand (SYNTHETIC baselines + figures)."""
    results = run_synthetic_baselines(
        num_seeds=args.num_seeds,
        boundary_seeds=args.boundary_seeds,
        base_seed=args.base_seed,
        call_budget=args.budget,
        output_path=args.results_path,
    )

    figure_paths: dict[str, str] = {}
    if not args.skip_figures:
        from visprobe.experiments.figures import generate_all_figures

        figure_paths = generate_all_figures(
            output_dir=args.assets_dir,
            baseline_results=results,
            demo_seed=args.demo_seed,
        )

    payload: dict[str, Any] = {
        "command": "experiments",
        "data_source": SYNTHETIC_DATA_SOURCE,
        "results_path": str(Path(args.results_path)),
        "figures": figure_paths,
        "summary": {
            "multi_tier_baselines": {
                name: {
                    "mean_total_calls": info["mean_total_calls"],
                    "p90_total_calls": info["p90_total_calls"],
                    "mean_total_n": info["mean_total_n"],
                    "p90_total_n": info["p90_total_n"],
                    "family_wise_error_rate": info["family_wise_error_rate"],
                }
                for name, info in results["multi_tier_baselines"].items()
            },
            "boundary_stress_summary": results["boundary_stress_suite"]["summary"],
        },
    }

    if as_json:
        print(json.dumps(payload, indent=2, ensure_ascii=True))
    else:
        print(
            _format_experiments_summary(
                results,
                results_path=str(Path(args.results_path)),
                figure_paths=figure_paths,
            )
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level VisProbe :class:`argparse.ArgumentParser`."""
    parser = argparse.ArgumentParser(
        prog="visprobe",
        description=(
            "VisProbe: Budgeted visual regression auditing toolkit with exact "
            "finite-population sequential testing."
        ),
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the VisProbe version and exit.",
    )
    parser.add_argument(
        "--json",
        dest="global_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    # Subcommand: demo
    demo_parser = subparsers.add_parser(
        "demo",
        help="Run offline replay on deterministic SYNTHETIC demo data (zero API calls).",
    )
    demo_parser.add_argument(
        "--tier",
        default="all",
        choices=["all", *DEFAULT_DEMO_REGRESSION_RATES.keys()],
        help="Synthetic tier to replay (default: all).",
    )
    demo_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_DEMO_SEED,
        help=f"Random seed for replay sampling order (default: {DEFAULT_DEMO_SEED}).",
    )
    demo_parser.add_argument(
        "--num-seeds",
        type=int,
        default=1,
        help="Number of sampling-order permutations to aggregate (default: 1).",
    )
    demo_parser.add_argument(
        "--checkpoints",
        type=str,
        default=None,
        help="Comma-separated checkpoint sample sizes (default: 100,150,200).",
    )
    demo_parser.add_argument(
        "--alphas",
        type=str,
        default=None,
        help="Comma-separated checkpoint alpha allocations (default: 0.010,0.015,0.025).",
    )
    demo_parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Acceptable population regression rate threshold (default: 0.05).",
    )
    demo_parser.add_argument(
        "--alpha-budget",
        type=float,
        default=None,
        help="Total alpha ceiling for the audit (default: 0.05).",
    )
    demo_parser.add_argument(
        "--json",
        dest="sub_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    # Subcommand: replay
    replay_parser = subparsers.add_parser(
        "replay",
        help="Replay a sequential audit on a frozen JSONL or CSV evaluation table.",
    )
    replay_parser.add_argument(
        "--input",
        required=True,
        help="Path to frozen evaluation results (.jsonl or .csv).",
    )
    replay_parser.add_argument(
        "--tier",
        required=True,
        help="Degradation tier identifier to replay (e.g., 256px, 128px, 96px).",
    )
    replay_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed controlling sampling order (default: 0).",
    )
    replay_parser.add_argument(
        "--num-seeds",
        type=int,
        default=1,
        help="Number of permutations to run; >1 aggregates multi-seed statistics (default: 1).",
    )
    replay_parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file (e.g., configs/example.yaml).",
    )
    replay_parser.add_argument(
        "--population-size",
        type=int,
        default=None,
        help="Expected finite population size N (must match actual tier record count).",
    )
    replay_parser.add_argument(
        "--checkpoints",
        type=str,
        default=None,
        help="Comma-separated checkpoint sample sizes (overrides config).",
    )
    replay_parser.add_argument(
        "--alphas",
        type=str,
        default=None,
        help="Comma-separated checkpoint alpha allocations (overrides config).",
    )
    replay_parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Acceptable population regression rate threshold (overrides config).",
    )
    replay_parser.add_argument(
        "--alpha-budget",
        type=float,
        default=None,
        help="Total alpha ceiling (overrides config).",
    )
    replay_parser.add_argument(
        "--json",
        dest="sub_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    # Subcommand: audit
    audit_parser = subparsers.add_parser(
        "audit",
        help="Run a live budgeted audit against an OpenAI-compatible VLM endpoint.",
    )
    audit_parser.add_argument(
        "--manifest",
        required=True,
        help="Path to a local POPE-derived JSONL manifest.",
    )
    audit_parser.add_argument(
        "--tier",
        required=True,
        help="Target degradation tier (e.g., 256px, 128px, 96px).",
    )
    audit_parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional YAML config file (e.g., configs/example.yaml).",
    )
    audit_parser.add_argument(
        "--population-size",
        type=int,
        default=None,
        help="Expected finite population size N (must match actual manifest item count).",
    )
    audit_parser.add_argument(
        "--min-valid-parse-rate",
        type=float,
        default=None,
        help=(
            "Pre-specified minimum valid Yes/No parse rate in (0, 1] required to "
            f"emit PASS (default: {DEFAULT_MIN_VALID_PARSE_RATE})."
        ),
    )
    audit_parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed controlling sampling order (default: 0).",
    )
    audit_parser.add_argument(
        "--budget",
        type=int,
        default=None,
        help=f"Maximum uncached VLM API calls allowed (default: {_DEFAULT_BUDGET_LIMIT}).",
    )
    audit_parser.add_argument(
        "--cache",
        type=str,
        default=None,
        help=f"SQLite cache file path (default: {_DEFAULT_CACHE_PATH}).",
    )
    audit_parser.add_argument(
        "--standard-size",
        type=int,
        default=None,
        help=f"Standard long-edge image size in pixels (default: {DEFAULT_STANDARD_SIZE}).",
    )
    audit_parser.add_argument(
        "--deduplicate-source-id",
        action="store_true",
        help="Deduplicate manifest entries by source_id (keeping first occurrence).",
    )
    audit_parser.add_argument(
        "--checkpoints",
        type=str,
        default=None,
        help="Comma-separated checkpoint sample sizes (overrides config).",
    )
    audit_parser.add_argument(
        "--alphas",
        type=str,
        default=None,
        help="Comma-separated checkpoint alpha allocations (overrides config).",
    )
    audit_parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help="Acceptable population regression rate threshold (overrides config).",
    )
    audit_parser.add_argument(
        "--alpha-budget",
        type=float,
        default=None,
        help="Total alpha ceiling (overrides config).",
    )
    audit_parser.add_argument(
        "--json",
        dest="sub_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    # Subcommand: agent-demo
    agent_demo_parser = subparsers.add_parser(
        "agent-demo",
        help="Run the guarded multi-tier agent workflow on SYNTHETIC demo data.",
    )
    agent_demo_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_DEMO_SEED,
        help=f"Random seed locking the shared sampling order (default: {DEFAULT_DEMO_SEED}).",
    )
    agent_demo_parser.add_argument(
        "--budget",
        type=int,
        default=_EXP_DEFAULT_BUDGET,
        help=f"Hard API call budget ceiling (default: {_EXP_DEFAULT_BUDGET}).",
    )
    agent_demo_parser.add_argument(
        "--health-check-size",
        type=int,
        default=_EXP_DEFAULT_HEALTH_CHECK_SIZE,
        help=(
            "Baseline-A health check sample size (0 to disable; "
            f"default: {_EXP_DEFAULT_HEALTH_CHECK_SIZE})."
        ),
    )
    agent_demo_parser.add_argument(
        "--policy",
        choices=["rule", "scripted"],
        default="rule",
        help="Deterministic agent policy to run (default: rule).",
    )
    agent_demo_parser.add_argument(
        "--json",
        dest="sub_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    # Subcommand: experiments
    exp_parser = subparsers.add_parser(
        "experiments",
        help="Run SYNTHETIC baseline comparisons and generate JSON + matplotlib figures.",
    )
    exp_parser.add_argument(
        "--num-seeds",
        type=int,
        default=500,
        help="Number of seeds for the 3-tier baseline sweep (default: 500).",
    )
    exp_parser.add_argument(
        "--boundary-seeds",
        type=int,
        default=1000,
        help="Number of seeds per K for the boundary stress sweep (default: 1000).",
    )
    exp_parser.add_argument(
        "--base-seed",
        type=int,
        default=0,
        help="Starting permutation seed (default: 0).",
    )
    exp_parser.add_argument(
        "--budget",
        type=int,
        default=_EXP_DEFAULT_BUDGET,
        help=f"Hard API call budget for multi-tier policies (default: {_EXP_DEFAULT_BUDGET}).",
    )
    exp_parser.add_argument(
        "--demo-seed",
        type=int,
        default=DEFAULT_DEMO_SEED,
        help=f"Seed used for the agent trajectory figure (default: {DEFAULT_DEMO_SEED}).",
    )
    exp_parser.add_argument(
        "--results-path",
        type=str,
        default="results/synthetic_baselines.json",
        help="Output JSON path for baseline results (default: results/synthetic_baselines.json).",
    )
    exp_parser.add_argument(
        "--assets-dir",
        type=str,
        default="assets",
        help="Output directory for generated PNG figures (default: assets).",
    )
    exp_parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Skip matplotlib figure generation and write JSON results only.",
    )
    exp_parser.add_argument(
        "--json",
        dest="sub_json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the VisProbe command-line interface.

    Args:
        argv: Optional sequence of command-line arguments. When ``None``,
            arguments are read from :data:`sys.argv[1:]`.

    Returns:
        Process exit status code (``0`` on success, non-zero on error).
    """
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.version:
        print(f"visprobe {__version__}")
        return 0

    if not args.command:
        parser.print_help()
        return 0

    as_json = bool(getattr(args, "global_json", False) or getattr(args, "sub_json", False))

    try:
        if args.command == "demo":
            return _handle_demo(args, as_json=as_json)
        if args.command == "replay":
            return _handle_replay(args, as_json=as_json)
        if args.command == "audit":
            return _handle_audit(args, as_json=as_json)
        if args.command == "agent-demo":
            return _handle_agent_demo(args, as_json=as_json)
        if args.command == "experiments":
            return _handle_experiments(args, as_json=as_json)
    except (FileNotFoundError, ValueError, TypeError, yaml.YAMLError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except VLMClientError as exc:
        print(f"VLM Error: {exc}", file=sys.stderr)
        return 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
