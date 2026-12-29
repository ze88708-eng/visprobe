"""Agent execution loop and structured transcript recorder.

:func:`run_agent` connects any :class:`~visprobe.agent.policies.AuditPolicy`
with a deterministic :class:`~visprobe.audit.session.AuditSession` strictly
through :func:`~visprobe.agent.tools.dispatch_tool`, recording a complete
JSON-serializable transcript of every step (tool name, arguments, outcome
status, guardrail error code, and concise result summary).
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Mapping
from typing import Any

from visprobe.agent.policies import AuditPolicy
from visprobe.agent.tools import dispatch_tool
from visprobe.audit.session import AuditSession
from visprobe.clients.cache import (
    redact_sensitive_text,
    redact_sensitive_value,
    runtime_env_secrets,
)


def summarize_tool_result(tool_name: str, result: Mapping[str, Any]) -> str:
    """Produce a concise single-line summary for a dispatched tool result."""
    ok = bool(result.get("ok", False))
    if not ok:
        code = result.get("error_code", "ERROR")
        msg = str(result.get("error", "Unknown error"))
        return f"REJECTED[{code}]: {msg}"

    payload = result.get("result")
    if not isinstance(payload, Mapping):
        return f"OK({tool_name})"

    if tool_name == "get_audit_state":
        budget = payload.get("budget", {})
        alpha = payload.get("alpha_ledger", {})
        tiers = payload.get("tiers", {})
        tier_str = ", ".join(
            f"{tid}:{info.get('decision')}(n={info.get('n_sampled')})"
            for tid, info in tiers.items()
        )
        return (
            f"state budget={budget.get('remaining')}/{budget.get('limit')} "
            f"alpha_spent={alpha.get('total_spent', 0.0):.5f}/{alpha.get('global_alpha', 0.05):.3f} "
            f"[{tier_str}]"
        )

    if tool_name == "run_health_check":
        return (
            f"health={payload.get('status')} n={payload.get('sample_size')} "
            f"acc_a={payload.get('baseline_accuracy_a', 0.0):.3f} "
            f"parse={payload.get('valid_parse_rate', 0.0):.3f} "
            f"calls={payload.get('new_calls_used')} "
            f"rem={payload.get('budget_remaining')}"
        )

    if tool_name == "sample_next_checkpoint":
        return (
            f"sampled {payload.get('tier_id')} cp={payload.get('checkpoint_index')} "
            f"n={payload.get('n_sampled')} k={payload.get('k_observed')} "
            f"new_calls={payload.get('total_new_calls')} "
            f"(cache_hits={payload.get('cached_a_hits')}) "
            f"rem={payload.get('budget_remaining')}"
        )

    if tool_name == "evaluate_checkpoint":
        return (
            f"eval {payload.get('tier_id')} cp={payload.get('checkpoint_index')} "
            f"n={payload.get('n')} k={payload.get('k')} -> {payload.get('decision')} "
            f"(p_pass={payload.get('p_value_pass', 0.0):.5f}, "
            f"p_fail={payload.get('p_value_fail', 0.0):.5f}, "
            f"alpha={payload.get('alpha_used', 0.0):.5f})"
        )

    if tool_name == "inspect_regressions":
        return (
            f"inspected {payload.get('tier_id')} "
            f"returned={payload.get('returned_count')}/"
            f"{payload.get('total_regressions_in_sampled')} "
            f"(n_sampled={payload.get('n_sampled')})"
        )

    if tool_name == "finalize_audit":
        tiers = payload.get("tiers", {})
        verdicts = ", ".join(
            f"{tid}={info.get('decision')}" for tid, info in tiers.items()
        )
        rec = payload.get("recommended_most_aggressive_safe_tier")
        return f"finalized [{verdicts}] recommended_safe={rec}"

    return f"OK({tool_name})"


def run_agent(
    policy: AuditPolicy,
    session: AuditSession,
    *,
    max_steps: int = 100,
) -> dict[str, Any]:
    """Execute an agent policy against a guarded :class:`AuditSession`.

    Args:
        policy: Scheduling policy implementing :class:`AuditPolicy`.
        session: Deterministic :class:`AuditSession` engine.
        max_steps: Hard upper bound on tool steps in the runner loop (``>= 1``).

    Returns:
        JSON-serializable dictionary containing ``policy_name``, ``finalized``,
        ``stop_reason``, ``total_steps``, ``guardrail_rejections``,
        ``tool_call_counts``, ``report`` (final report dict or ``None``),
        ``final_state``, and full ``transcript``.

    Raises:
        TypeError: If ``session`` or ``max_steps`` has an invalid type.
        ValueError: If ``max_steps < 1``.
    """
    if not isinstance(session, AuditSession):
        raise TypeError(f"session must be an AuditSession, got {type(session).__name__}.")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise TypeError(f"max_steps must be an int, got {type(max_steps).__name__}.")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}.")

    if hasattr(policy, "reset") and callable(policy.reset):
        policy.reset()

    transcript: list[dict[str, Any]] = []
    tool_counts: Counter[str] = Counter()
    guardrail_rejections = 0
    last_result: dict[str, Any] | None = None
    stop_reason = "max_steps_reached"

    for step_idx in range(max_steps):
        if session.is_finalized:
            stop_reason = "finalized"
            break

        action = policy.next_action(last_result, step_idx)
        if action is None:
            stop_reason = "finalized" if session.is_finalized else "policy_halted"
            break

        env_secrets = runtime_env_secrets()
        safe_tool_name = (
            redact_sensitive_text(action.tool_name, extra_secrets=env_secrets)
            if isinstance(action.tool_name, str)
            else action.tool_name
        )
        raw_args = (
            dict(action.arguments)
            if isinstance(action.arguments, Mapping)
            else action.arguments
        )
        safe_arguments = redact_sensitive_value(raw_args, extra_secrets=env_secrets)
        safe_rationale = (
            redact_sensitive_text(action.rationale, extra_secrets=env_secrets)
            if isinstance(action.rationale, str)
            else action.rationale
        )

        result = dispatch_tool(session, safe_tool_name, safe_arguments)
        safe_result = redact_sensitive_value(result, extra_secrets=env_secrets)
        ok = bool(safe_result.get("ok", False))
        if not ok:
            guardrail_rejections += 1

        tool_counts[safe_tool_name] += 1
        summary = summarize_tool_result(safe_tool_name, safe_result)
        transcript.append(
            {
                "step": step_idx,
                "tool_name": safe_tool_name,
                "arguments": (
                    copy.deepcopy(dict(safe_arguments))
                    if isinstance(safe_arguments, Mapping)
                    else copy.deepcopy(safe_arguments)
                ),
                "rationale": safe_rationale,
                "ok": ok,
                "error_code": safe_result.get("error_code"),
                "result_summary": summary,
                "result": safe_result,
            }
        )
        last_result = safe_result

        if session.is_finalized:
            stop_reason = "finalized"
            break

    return {
        "policy_name": policy.name,
        "finalized": session.is_finalized,
        "stop_reason": stop_reason,
        "total_steps": len(transcript),
        "guardrail_rejections": guardrail_rejections,
        "tool_call_counts": dict(sorted(tool_counts.items())),
        "report": session.final_report,
        "final_state": session.get_audit_state(),
        "transcript": transcript,
    }


def format_agent_run(run_result: Mapping[str, Any]) -> str:
    """Format an agent run transcript and finalized report for human-readable output."""
    lines: list[str] = [
        f"Policy: {run_result['policy_name']} | Finalized: {run_result['finalized']} "
        f"| Steps: {run_result['total_steps']} "
        f"| Guardrail Rejections: {run_result['guardrail_rejections']}",
        "",
        "Transcript:",
    ]
    for entry in run_result["transcript"]:
        args_str = ", ".join(f"{k}={v!r}" for k, v in entry["arguments"].items())
        status_tag = "OK" if entry["ok"] else "ERR"
        lines.append(
            f"  [{entry['step']:02d}] ({status_tag}) "
            f"{entry['tool_name']}({args_str}) -> {entry['result_summary']}"
        )

    report = run_result.get("report")
    if isinstance(report, Mapping):
        calls = report["call_accounting"]
        alpha = report["alpha_ledger"]
        lines.extend(
            [
                "",
                "Final Engine Verdicts (Immutable):",
            ]
        )
        for tid, info in report["tiers"].items():
            tm = info["transition_matrix"]
            rate = info["regression_rate"]
            rate_str = f"{rate:.4f}" if isinstance(rate, (int, float)) else "N/A"
            lines.append(
                f"  - {tid}: {info['decision']} (reason={info['stopped_reason']}, "
                f"n={info['n_sampled']}, k={info['k_observed']}, R_harm={rate_str}, "
                f"1->1={tm['a1_b1_both_correct']}, 1->0={tm['a1_b0_regression']}, "
                f"0->1={tm['a0_b1_recovery']}, 0->0={tm['a0_b0_both_wrong']})"
            )
        lines.extend(
            [
                f"  Recommended most aggressive safe tier: "
                f"{report['recommended_most_aggressive_safe_tier']}",
                (
                    f"  Calls: used={calls['budget_used']}/{calls['budget_limit']} "
                    f"(remaining={calls['budget_remaining']}, "
                    f"baseline_A_cache_hits={calls['cache_hits']})"
                ),
                (
                    f"  Alpha ledger: spent={alpha['total_spent']:.5f} / "
                    f"allocated={alpha['total_allocated']:.5f} "
                    f"(global_alpha={alpha['global_alpha']:.5f})"
                ),
                f"  Agent summary notes: {report['agent_summary_notes']}",
            ]
        )
    return "\n".join(lines)
