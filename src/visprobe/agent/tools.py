"""Tool schemas and guarded dispatch for the 6 VisProbe AuditSession tools.

All tool calls pass through :func:`dispatch_tool`, which validates tool names
and JSON argument schemas strictly (rejecting unknown tools, missing required
fields, unexpected extra parameters, and invalid types including ``bool`` for
``int``) and converts guardrail, budget, and alpha exceptions into structured
JSON-serializable error dictionaries without crashing the caller.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

from visprobe.audit.budget import BudgetExceededError
from visprobe.audit.session import (
    MAX_INSPECT_REGRESSIONS_LIMIT,
    AuditSession,
    GuardrailViolationError,
)
from visprobe.stats.sequential import AlphaBudgetExceededError

TOOL_SCHEMAS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "get_audit_state",
            "description": (
                "Inspect the current deterministic audit ledger: remaining API call "
                "budget, cached baseline-A count, global and per-tier alpha budgets, "
                "health check status, per-tier checkpoint progress/decisions, and "
                "whether finalize_audit is currently permitted. Never reveals "
                "unsampled items or hidden population truth."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_health_check",
            "description": (
                "Run the session-preset one-time baseline-A health check (parse "
                "rate, baseline accuracy, repeat-call jitter) on the seed-locked "
                "prefix strictly before any tier sampling begins. Takes no "
                "arguments, cannot be repeated or run after sampling starts, and "
                "never inspects degraded arm B outcomes. If UNHEALTHY, further "
                "sampling is blocked and finalize_audit should be called. Cached "
                "baseline-A calls are reused across tiers at zero extra cost."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sample_next_checkpoint",
            "description": (
                "Advance the specified degradation tier to its next pre-specified "
                "checkpoint along the seed-locked sampling order, automatically "
                "reusing cached baseline-A results. Rejected if a previous checkpoint "
                "awaits evaluation, the tier is already decided, checkpoints are "
                "exhausted, or remaining API call budget is insufficient."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tier_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Configured degradation tier identifier (e.g., '256px', '128px', '96px').",
                    }
                },
                "required": ["tier_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "evaluate_checkpoint",
            "description": (
                "Run the exact finite-population hypergeometric test for the newly "
                "sampled checkpoint of tier_id and atomically record its pre-allocated "
                "alpha expenditure in the global alpha ledger. Returns an immutable "
                "verdict (PASS, FAIL, CONTINUE, or INCONCLUSIVE) and observed "
                "transition matrix."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tier_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Configured degradation tier identifier to evaluate.",
                    }
                },
                "required": ["tier_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_regressions",
            "description": (
                "Inspect observed A=1 -> B=0 regression items strictly within the "
                "already-sampled prefix of tier_id. Rejected if no items have been "
                "sampled yet; unsampled items are never accessible."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tier_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": "Configured degradation tier identifier to inspect.",
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_INSPECT_REGRESSIONS_LIMIT,
                        "default": 5,
                        "description": "Maximum number of already-sampled regression items to return.",
                    },
                },
                "required": ["tier_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finalize_audit",
            "description": (
                "Finalize the audit session and emit the structured report. Permitted "
                "only when no sampled checkpoint awaits evaluation and either all "
                "tiers are decided, remaining budget cannot cover any undecided tier's "
                "next checkpoint, or a health check flagged UNHEALTHY. summary_notes "
                "are stored qualitatively and cannot modify engine verdicts."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "summary_notes": {
                        "type": "string",
                        "description": "Qualitative engineering summary notes attached to the final report.",
                    }
                },
                "required": ["summary_notes"],
                "additionalProperties": False,
            },
        },
    },
)

TOOL_NAMES: frozenset[str] = frozenset(
    schema["function"]["name"] for schema in TOOL_SCHEMAS
)


def get_tool_schemas() -> list[dict[str, Any]]:
    """Return a fresh deep copy of the 6 OpenAI-compatible tool JSON schemas."""
    return [copy.deepcopy(schema) for schema in TOOL_SCHEMAS]


def _error_response(
    tool_name: str,
    error_code: str,
    message: str,
) -> dict[str, Any]:
    """Construct a structured, JSON-serializable tool error response."""
    return {
        "ok": False,
        "tool": tool_name,
        "error_code": error_code,
        "error": message,
    }


def _parse_arguments(
    tool_name: str,
    raw_arguments: Mapping[str, Any] | str | None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Parse and validate that raw tool arguments represent a JSON object."""
    if raw_arguments is None:
        return {}, None
    if isinstance(raw_arguments, str):
        stripped = raw_arguments.strip()
        if not stripped:
            return {}, None
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return None, _error_response(
                tool_name,
                "INVALID_ARGUMENTS",
                f"Arguments JSON string could not be parsed: {exc.msg}.",
            )
        if not isinstance(parsed, dict):
            return None, _error_response(
                tool_name,
                "INVALID_ARGUMENTS",
                f"Tool arguments must decode to a JSON object, got {type(parsed).__name__}.",
            )
        return parsed, None
    if isinstance(raw_arguments, Mapping):
        if not all(isinstance(k, str) for k in raw_arguments.keys()):
            return None, _error_response(
                tool_name,
                "INVALID_ARGUMENTS",
                "All tool argument keys must be strings.",
            )
        return dict(raw_arguments), None
    return None, _error_response(
        tool_name,
        "INVALID_ARGUMENTS",
        f"Tool arguments must be a mapping, JSON object string, or None; "
        f"got {type(raw_arguments).__name__}.",
    )


def _validate_keys(
    tool_name: str,
    args: Mapping[str, Any],
    *,
    required: frozenset[str],
    optional: frozenset[str] = frozenset(),
) -> dict[str, Any] | None:
    """Validate required and allowed argument keys (strict additionalProperties=False)."""
    allowed = required | optional
    unexpected = sorted(set(args.keys()) - allowed)
    if unexpected:
        return _error_response(
            tool_name,
            "INVALID_ARGUMENTS",
            f"Unexpected argument(s) for {tool_name!r}: {', '.join(unexpected)}.",
        )
    missing = sorted(required - set(args.keys()))
    if missing:
        return _error_response(
            tool_name,
            "INVALID_ARGUMENTS",
            f"Missing required argument(s) for {tool_name!r}: {', '.join(missing)}.",
        )
    return None


def _validate_non_empty_str(
    tool_name: str,
    arg_name: str,
    value: object,
) -> tuple[str | None, dict[str, Any] | None]:
    if not isinstance(value, str) or not value.strip():
        return None, _error_response(
            tool_name,
            "INVALID_ARGUMENTS",
            f"Argument {arg_name!r} must be a non-empty string, got {value!r}.",
        )
    return value, None


def _validate_str(
    tool_name: str,
    arg_name: str,
    value: object,
) -> tuple[str | None, dict[str, Any] | None]:
    if not isinstance(value, str):
        return None, _error_response(
            tool_name,
            "INVALID_ARGUMENTS",
            f"Argument {arg_name!r} must be a string, got {type(value).__name__}.",
        )
    return value, None


def _validate_int(
    tool_name: str,
    arg_name: str,
    value: object,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> tuple[int | None, dict[str, Any] | None]:
    if isinstance(value, bool) or not isinstance(value, int):
        return None, _error_response(
            tool_name,
            "INVALID_ARGUMENTS",
            f"Argument {arg_name!r} must be an integer, got {type(value).__name__}.",
        )
    if min_value is not None and value < min_value:
        return None, _error_response(
            tool_name,
            "INVALID_ARGUMENTS",
            f"Argument {arg_name!r} must be >= {min_value}, got {value}.",
        )
    if max_value is not None and value > max_value:
        return None, _error_response(
            tool_name,
            "INVALID_ARGUMENTS",
            f"Argument {arg_name!r} must be <= {max_value}, got {value}.",
        )
    return value, None


def dispatch_tool(
    session: AuditSession,
    tool_name: object,
    arguments: Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Validate and execute one of the 6 AuditSession tools safely.

    Unknown tools, invalid argument payloads, guardrail violations, budget
    exhaustion, and alpha-ledger errors are all converted into structured
    JSON-serializable error dictionaries (``ok=False``) rather than raising.

    Args:
        session: Active :class:`AuditSession` engine.
        tool_name: Name of the tool to invoke.
        arguments: Argument mapping, JSON object string, or ``None``.

    Returns:
        JSON-serializable dictionary containing ``ok``, ``tool``, and either
        ``result`` (on success) or ``error_code`` and ``error`` (on failure).
    """
    if not isinstance(session, AuditSession):
        return _error_response(
            str(tool_name),
            "INVALID_SESSION",
            f"session must be an AuditSession, got {type(session).__name__}.",
        )

    if not isinstance(tool_name, str) or not tool_name.strip():
        return _error_response(
            repr(tool_name),
            "UNKNOWN_TOOL",
            f"Tool name must be a non-empty string, got {tool_name!r}.",
        )

    if tool_name not in TOOL_NAMES:
        return _error_response(
            tool_name,
            "UNKNOWN_TOOL",
            f"Unknown tool {tool_name!r}. Allowed tools: {sorted(TOOL_NAMES)}.",
        )

    args, parse_err = _parse_arguments(tool_name, arguments)
    if parse_err is not None:
        return parse_err
    assert args is not None

    try:
        if tool_name == "get_audit_state":
            key_err = _validate_keys(tool_name, args, required=frozenset())
            if key_err is not None:
                return key_err
            result = session.get_audit_state()

        elif tool_name == "run_health_check":
            key_err = _validate_keys(tool_name, args, required=frozenset())
            if key_err is not None:
                return key_err
            result = session.run_health_check()

        elif tool_name == "sample_next_checkpoint":
            key_err = _validate_keys(
                tool_name, args, required=frozenset({"tier_id"})
            )
            if key_err is not None:
                return key_err
            tier_id, val_err = _validate_non_empty_str(
                tool_name, "tier_id", args["tier_id"]
            )
            if val_err is not None:
                return val_err
            assert tier_id is not None
            result = session.sample_next_checkpoint(tier_id=tier_id)

        elif tool_name == "evaluate_checkpoint":
            key_err = _validate_keys(
                tool_name, args, required=frozenset({"tier_id"})
            )
            if key_err is not None:
                return key_err
            tier_id, val_err = _validate_non_empty_str(
                tool_name, "tier_id", args["tier_id"]
            )
            if val_err is not None:
                return val_err
            assert tier_id is not None
            result = session.evaluate_checkpoint(tier_id=tier_id)

        elif tool_name == "inspect_regressions":
            key_err = _validate_keys(
                tool_name,
                args,
                required=frozenset({"tier_id"}),
                optional=frozenset({"limit"}),
            )
            if key_err is not None:
                return key_err
            tier_id, val_err = _validate_non_empty_str(
                tool_name, "tier_id", args["tier_id"]
            )
            if val_err is not None:
                return val_err
            assert tier_id is not None
            limit_raw = args.get("limit", 5)
            limit, lim_err = _validate_int(
                tool_name,
                "limit",
                limit_raw,
                min_value=1,
                max_value=MAX_INSPECT_REGRESSIONS_LIMIT,
            )
            if lim_err is not None:
                return lim_err
            assert limit is not None
            result = session.inspect_regressions(tier_id=tier_id, limit=limit)

        elif tool_name == "finalize_audit":
            key_err = _validate_keys(
                tool_name, args, required=frozenset({"summary_notes"})
            )
            if key_err is not None:
                return key_err
            notes, val_err = _validate_str(
                tool_name, "summary_notes", args["summary_notes"]
            )
            if val_err is not None:
                return val_err
            assert notes is not None
            result = session.finalize_audit(summary_notes=notes)

        else:  # pragma: no cover - unreachable due to TOOL_NAMES guard above
            return _error_response(
                tool_name,
                "UNKNOWN_TOOL",
                f"Unknown tool {tool_name!r}.",
            )

    except GuardrailViolationError as exc:
        return _error_response(tool_name, exc.code, exc.message)
    except BudgetExceededError as exc:
        return _error_response(tool_name, "BUDGET_EXCEEDED", str(exc))
    except AlphaBudgetExceededError as exc:
        return _error_response(tool_name, "ALPHA_BUDGET_EXCEEDED", str(exc))
    except (KeyError, ValueError, TypeError) as exc:
        return _error_response(tool_name, "INVALID_ARGUMENTS", str(exc))

    return {
        "ok": True,
        "tool": tool_name,
        "result": result,
    }
