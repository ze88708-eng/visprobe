"""Agent policies for orchestrating guarded VisProbe multi-tier audits.

Implements:
    - :class:`RulePolicy`: Deterministic mild-to-aggressive rule-based baseline
      (health check -> per-tier sequential sampling & evaluation -> regression
      inspection -> finalize).
    - :class:`ScriptedPolicy`: Executes a preset action sequence for unit tests
      and deterministic demos.
    - :class:`ScriptedAgentPolicy`: Deterministic adaptive middle-out scripted
      agent tree (probes the middle tier first, then branches toward aggressive
      or conservative tiers based on the verdict) driven strictly via the 6
      guarded tools.
    - :class:`LLMAuditPolicy`: OpenAI-compatible chat-completions + tool-calling
      policy built strictly on Python's standard library (:mod:`urllib.request`),
      reusing Step 2's credential scrubbing, cross-origin redirect blocking, and
      bounded-attempt budget guards. Never makes live calls without credentials;
      supports an injectable mock transport for offline testing.
"""

from __future__ import annotations

import copy
import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from visprobe.agent.tools import get_tool_schemas
from visprobe.audit.budget import BudgetExceededError, BudgetGuard
from visprobe.clients.cache import redact_sensitive_text, runtime_env_secrets
from visprobe.clients.vlm import (
    RETRYABLE_HTTP_STATUSES,
    _build_endpoint_url,
    _request_has_authorization,
    _sanitize_url_for_display,
    _scrub_secret,
    _url_origin,
)

ENV_AGENT_API_KEY: str = "VISPROBE_AGENT_API_KEY"
ENV_AGENT_BASE_URL: str = "VISPROBE_AGENT_BASE_URL"
ENV_AGENT_MODEL: str = "VISPROBE_AGENT_MODEL"

_MAX_ERROR_BODY_READ_BYTES: int = 65536
_AUTH_BEARER_RE = re.compile(r"(?i)(authorization\s*:\s*bearer\s+)\S+")
_SENSITIVE_QUERY_KEY_SUBSTRINGS: tuple[str, ...] = (
    "key",
    "token",
    "secret",
    "auth",
    "pass",
    "sig",
    "cred",
)

LLM_AUDIT_SYSTEM_PROMPT: str = (
    "You are the VisProbe Visual Regression Auditing Agent. Your task is to "
    "orchestrate a budgeted multi-tier visual regression audit strictly through "
    "the 6 provided deterministic tools: get_audit_state, run_health_check, "
    "sample_next_checkpoint, evaluate_checkpoint, inspect_regressions, and "
    "finalize_audit.\n\n"
    "Hard Statistical Guardrails (enforced by the deterministic engine):\n"
    "1. You MUST act exclusively through tool calls; never fabricate verdicts "
    "or sample metrics in plain text.\n"
    "2. Sampling order is seed-locked across all tiers; you cannot cherry-pick "
    "items, inspect unsampled items, or reorder samples.\n"
    "3. You cannot skip checkpoints or sample the next checkpoint before "
    "calling evaluate_checkpoint on the currently reached checkpoint.\n"
    "4. Each checkpoint's exact hypergeometric test and pre-allocated alpha "
    "expenditure are bound in a global alpha ledger; duplicate evaluation and "
    "alpha overspend are strictly blocked.\n"
    "5. API call budget is a hard ceiling; baseline-A responses are cached and "
    "reused across tiers.\n"
    "6. PASS, FAIL, and INCONCLUSIVE verdicts are written exclusively by the "
    "deterministic statistical engine. INCONCLUSIVE is a first-class, honest "
    "output whenever budget is insufficient or evidence near the tolerance "
    "boundary does not justify a conclusive verdict—never guess.\n\n"
    "Recommended workflow:\n"
    "- Call get_audit_state to observe tiers, checkpoints, and remaining budget.\n"
    "- Optionally call run_health_check (with no arguments; sample size is preset "
    "by the session) once strictly before any tier sampling begins; repeating it "
    "or calling it after sampling starts is blocked. If UNHEALTHY, further "
    "sampling is blocked and you should finalize_audit promptly with an explanation.\n"
    "- Sample and evaluate tiers sequentially until all tiers reach terminal "
    "decisions or remaining budget cannot afford any undecided tier's next "
    "checkpoint.\n"
    "- Optionally call inspect_regressions on sampled tiers with observed "
    "regressions to enrich your engineering summary.\n"
    "- Call finalize_audit with concise qualitative summary_notes once permitted."
)


class AgentClientError(RuntimeError):
    """Base exception raised by :class:`LLMAuditPolicy`."""


class AgentConfigurationError(AgentClientError):
    """Raised when required agent LLM environment variables or config are missing."""


class AgentRequestError(AgentClientError):
    """Raised when an HTTP/transport call to the agent LLM endpoint fails."""


def check_agent_env(env: Mapping[str, str] | None = None) -> list[str]:
    """Return names of missing or blank required agent LLM environment variables."""
    source = os.environ if env is None else env
    missing: list[str] = []
    for var_name in (ENV_AGENT_API_KEY, ENV_AGENT_BASE_URL, ENV_AGENT_MODEL):
        value = source.get(var_name)
        if value is None or not value.strip():
            missing.append(var_name)
    return missing


@dataclass(frozen=True)
class PolicyAction:
    """One tool invocation proposed by an :class:`AuditPolicy`."""

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""


@runtime_checkable
class AuditPolicy(Protocol):
    """Protocol implemented by all VisProbe agent scheduling policies."""

    @property
    def name(self) -> str:
        """Human-readable policy identifier."""
        ...

    def reset(self) -> None:
        """Reset any internal episode state before a new audit run."""
        ...

    def next_action(
        self,
        last_tool_result: Mapping[str, Any] | None,
        step_index: int,
    ) -> PolicyAction | None:
        """Choose the next tool action given the previous tool output, or ``None`` to halt."""
        ...


class _BaseDeterministicPolicy:
    """Shared state-tracking helpers for deterministic tool-driven policies."""

    def __init__(
        self,
        *,
        health_check_size: int = 20,
        inspect_limit: int = 5,
    ) -> None:
        if isinstance(health_check_size, bool) or not isinstance(health_check_size, int):
            raise TypeError(
                f"health_check_size must be an int, got {type(health_check_size).__name__}."
            )
        if health_check_size < 0:
            raise ValueError(f"health_check_size must be >= 0, got {health_check_size}.")
        if isinstance(inspect_limit, bool) or not isinstance(inspect_limit, int):
            raise TypeError(
                f"inspect_limit must be an int, got {type(inspect_limit).__name__}."
            )
        if inspect_limit < 0:
            raise ValueError(f"inspect_limit must be >= 0, got {inspect_limit}.")

        self._health_check_size: int = health_check_size
        self._inspect_limit: int = inspect_limit
        self._state: dict[str, Any] | None = None
        self._session_health_check_size: int = health_check_size
        self._can_run_health_check: bool = False
        self._health_attempted: bool = False
        self._health_unhealthy: bool = False
        self._inspected_tiers: set[str] = set()
        self._pending_eval_tier: str | None = None
        self._need_state_refresh: bool = False
        self._finalized_sent: bool = False
        self._tier_decisions: dict[str, str] = {}
        self._tier_n: dict[str, int] = {}
        self._tier_k: dict[str, int] = {}
        self._tier_checkpoints: dict[str, list[int]] = {}
        self._tier_next_cp: dict[str, int | None] = {}
        self._tier_order: list[str] = []
        self._budget_remaining: int = 0
        self._baseline_a_cached: int = 0
        self._population_size: int = 0

    def reset(self) -> None:
        self._state = None
        self._session_health_check_size = self._health_check_size
        self._can_run_health_check = False
        self._health_attempted = False
        self._health_unhealthy = False
        self._inspected_tiers.clear()
        self._pending_eval_tier = None
        self._need_state_refresh = False
        self._finalized_sent = False
        self._tier_decisions.clear()
        self._tier_n.clear()
        self._tier_k.clear()
        self._tier_checkpoints.clear()
        self._tier_next_cp.clear()
        self._tier_order = []
        self._budget_remaining = 0
        self._baseline_a_cached = 0
        self._population_size = 0

    def _ingest_tool_result(self, last_tool_result: Mapping[str, Any] | None) -> None:
        if last_tool_result is None:
            return
        tool = last_tool_result.get("tool")
        ok = bool(last_tool_result.get("ok", False))
        payload = last_tool_result.get("result")

        if not ok:
            self._need_state_refresh = True
            return

        if not isinstance(payload, Mapping):
            return

        if tool == "get_audit_state":
            self._state = dict(payload)
            self._need_state_refresh = False
            self._population_size = int(payload["population_size"])
            self._tier_order = list(payload["tier_order"])
            self._budget_remaining = int(payload["budget"]["remaining"])
            self._baseline_a_cached = int(payload["baseline_a_cached_count"])
            if "health_check_sample_size" in payload:
                self._session_health_check_size = int(payload["health_check_sample_size"])
            self._can_run_health_check = bool(payload.get("can_run_health_check", False))
            hc = payload.get("health_check")
            if isinstance(hc, Mapping):
                self._health_attempted = True
                self._health_unhealthy = hc.get("status") == "UNHEALTHY"
            self._pending_eval_tier = None
            for tid, info in payload["tiers"].items():
                self._tier_decisions[tid] = str(info["decision"])
                self._tier_n[tid] = int(info["n_sampled"])
                self._tier_k[tid] = int(info["k_observed"])
                self._tier_checkpoints[tid] = list(info["checkpoints"])
                self._tier_next_cp[tid] = info["next_checkpoint_index"]
                if info.get("pending_evaluation"):
                    self._pending_eval_tier = tid

        elif tool == "run_health_check":
            self._health_attempted = True
            self._can_run_health_check = False
            self._health_unhealthy = payload.get("status") == "UNHEALTHY"
            self._budget_remaining = int(payload["budget_remaining"])
            self._baseline_a_cached = max(
                self._baseline_a_cached, int(payload["sample_size"])
            )

        elif tool == "sample_next_checkpoint":
            self._can_run_health_check = False
            tid = str(payload["tier_id"])
            n_sampled = int(payload["n_sampled"])
            self._tier_n[tid] = n_sampled
            self._tier_k[tid] = int(payload["k_observed"])
            self._budget_remaining = int(payload["budget_remaining"])
            self._baseline_a_cached = max(self._baseline_a_cached, n_sampled)
            self._pending_eval_tier = tid
            cp_idx = int(payload["checkpoint_index"])
            cps = self._tier_checkpoints.get(tid, [])
            self._tier_next_cp[tid] = cp_idx + 1 if cp_idx + 1 < len(cps) else None

        elif tool == "evaluate_checkpoint":
            tid = str(payload["tier_id"])
            decision = str(payload["decision"])
            self._tier_decisions[tid] = decision
            self._pending_eval_tier = None
            if decision in {"PASS", "FAIL", "INCONCLUSIVE"}:
                self._tier_next_cp[tid] = None

        elif tool == "inspect_regressions":
            tid = str(payload["tier_id"])
            self._inspected_tiers.add(tid)

        elif tool == "finalize_audit":
            self._finalized_sent = True

    def _is_decided(self, tid: str) -> bool:
        return self._tier_decisions.get(tid) in {"PASS", "FAIL", "INCONCLUSIVE"}

    def _estimate_next_calls(self, tid: str) -> int | None:
        if self._is_decided(tid):
            return None
        nxt = self._tier_next_cp.get(tid)
        if nxt is None:
            return None
        cps = self._tier_checkpoints.get(tid, [])
        if nxt >= len(cps):
            return None
        target_n = cps[nxt]
        prev_n = self._tier_n.get(tid, 0)
        new_a = max(0, target_n - self._baseline_a_cached)
        new_b = target_n - prev_n
        return new_a + new_b

    def _is_affordable(self, tid: str) -> bool:
        needed = self._estimate_next_calls(tid)
        return needed is not None and needed <= self._budget_remaining

    def _build_summary_notes(self, policy_label: str) -> str:
        parts = []
        for tid in self._tier_order:
            raw_dec = self._tier_decisions.get(tid, "INCONCLUSIVE")
            final_dec = (
                raw_dec if raw_dec in {"PASS", "FAIL", "INCONCLUSIVE"} else "INCONCLUSIVE"
            )
            parts.append(
                f"{tid}={final_dec}(k={self._tier_k.get(tid, 0)}/n={self._tier_n.get(tid, 0)})"
            )
        if self._health_unhealthy:
            return (
                f"{policy_label} aborted early after UNHEALTHY health check; "
                f"tier states: {', '.join(parts)}."
            )
        return f"{policy_label} completed guarded multi-tier audit: {', '.join(parts)}."

    def _choose_next_tier(self) -> str | None:
        raise NotImplementedError

    def next_action(
        self,
        last_tool_result: Mapping[str, Any] | None,
        step_index: int,
    ) -> PolicyAction | None:
        self._ingest_tool_result(last_tool_result)
        if self._finalized_sent:
            return None

        if self._state is None or self._need_state_refresh:
            return PolicyAction(
                tool_name="get_audit_state",
                arguments={},
                rationale="Inspect initial or refreshed audit ledger state.",
            )

        if self._pending_eval_tier is not None:
            tid = self._pending_eval_tier
            return PolicyAction(
                tool_name="evaluate_checkpoint",
                arguments={"tier_id": tid},
                rationale=f"Evaluate newly sampled checkpoint for {tid}.",
            )

        if not self._health_attempted and self._health_check_size > 0:
            if self._can_run_health_check:
                hc_size = self._session_health_check_size
                needed_hc = max(0, hc_size - self._baseline_a_cached)
                if hc_size >= 1 and needed_hc <= self._budget_remaining:
                    return PolicyAction(
                        tool_name="run_health_check",
                        arguments={},
                        rationale=(
                            f"Run session-preset baseline-A health check on {hc_size} "
                            "seed-locked items before committing tier budget."
                        ),
                    )
            self._health_attempted = True

        if self._health_unhealthy:
            return PolicyAction(
                tool_name="finalize_audit",
                arguments={"summary_notes": self._build_summary_notes(self.name)},
                rationale="Abort audit with INCONCLUSIVE due to UNHEALTHY health check.",
            )

        next_tier = self._choose_next_tier()
        if next_tier is not None:
            return PolicyAction(
                tool_name="sample_next_checkpoint",
                arguments={"tier_id": next_tier},
                rationale=f"Sample next checkpoint for tier {next_tier}.",
            )

        if self._inspect_limit > 0:
            for tid in self._tier_order:
                if (
                    self._tier_n.get(tid, 0) > 0
                    and self._tier_k.get(tid, 0) > 0
                    and tid not in self._inspected_tiers
                ):
                    return PolicyAction(
                        tool_name="inspect_regressions",
                        arguments={"tier_id": tid, "limit": self._inspect_limit},
                        rationale=(
                            f"Inspect up to {self._inspect_limit} already-sampled "
                            f"regression example(s) for {tid}."
                        ),
                    )

        return PolicyAction(
            tool_name="finalize_audit",
            arguments={"summary_notes": self._build_summary_notes(self.name)},
            rationale="All affordable tiers evaluated; finalize audit report.",
        )


class RulePolicy(_BaseDeterministicPolicy):
    """Deterministic mild-to-aggressive rule-based scheduler (strong baseline).

    Workflow:
        1. ``get_audit_state()``
        2. ``run_health_check()`` (if enabled by policy and affordable)
        3. Traverse tiers strictly in ``tier_order`` (mild to aggressive),
           sampling and evaluating each tier until decided or unaffordable.
        4. Inspect observed regressions on sampled tiers with ``k > 0``.
        5. ``finalize_audit(summary_notes)``
    """

    @property
    def name(self) -> str:
        return "RulePolicy"

    def _choose_next_tier(self) -> str | None:
        for tid in self._tier_order:
            if not self._is_decided(tid) and self._is_affordable(tid):
                return tid
        return None


class ScriptedAgentPolicy(_BaseDeterministicPolicy):
    """Deterministic middle-out adaptive scripted agent policy.

    Models the multi-tier exploration tree from the VisProbe agent design
    without calling an external LLM:
        1. Starts at the middle candidate tier (e.g., ``128px`` in
           ``['256px', '128px', '96px']``).
        2. If the middle tier ``PASS``es, prioritizes probing more aggressive
           tiers next (e.g., ``96px``) before confirming conservative tiers
           (e.g., ``256px``).
        3. If the middle tier ``FAIL``s or is ``INCONCLUSIVE``, prioritizes
           conservative tiers (e.g., ``256px``) to locate a safe fallback before
           spending remaining budget on aggressive tiers.
    """

    @property
    def name(self) -> str:
        return "ScriptedAgentPolicy"

    def _choose_next_tier(self) -> str | None:
        n_tiers = len(self._tier_order)
        if n_tiers == 0:
            return None
        mid_idx = n_tiers // 2
        mid_tier = self._tier_order[mid_idx]
        if not self._is_decided(mid_tier) and self._is_affordable(mid_tier):
            return mid_tier

        mild_tiers = list(reversed(self._tier_order[:mid_idx]))
        aggressive_tiers = list(self._tier_order[mid_idx + 1 :])

        mid_decision = self._tier_decisions.get(mid_tier)
        if mid_decision == "PASS":
            priority = aggressive_tiers + mild_tiers
        else:
            priority = mild_tiers + aggressive_tiers

        for tid in priority:
            if not self._is_decided(tid) and self._is_affordable(tid):
                return tid
        return None


class ScriptedPolicy:
    """Executes a fixed preset sequence of tool actions (for tests and demos)."""

    def __init__(
        self,
        actions: Sequence[
            PolicyAction | tuple[str, Mapping[str, Any]] | Mapping[str, Any]
        ],
        *,
        name: str = "ScriptedPolicy",
        stop_on_error: bool = False,
    ) -> None:
        normalized: list[PolicyAction] = []
        for idx, item in enumerate(actions):
            if isinstance(item, PolicyAction):
                normalized.append(item)
            elif isinstance(item, tuple) and len(item) == 2:
                t_name, t_args = item
                if not isinstance(t_name, str) or not isinstance(t_args, Mapping):
                    raise TypeError(
                        f"actions[{idx}] tuple must be (str, Mapping), got {item!r}."
                    )
                normalized.append(PolicyAction(tool_name=t_name, arguments=dict(t_args)))
            elif isinstance(item, Mapping):
                t_name = item.get("tool_name")
                t_args = item.get("arguments", {})
                rationale = str(item.get("rationale", ""))
                if not isinstance(t_name, str) or not isinstance(t_args, Mapping):
                    raise TypeError(
                        f"actions[{idx}] mapping must contain string 'tool_name' and "
                        f"mapping 'arguments', got {item!r}."
                    )
                normalized.append(
                    PolicyAction(
                        tool_name=t_name,
                        arguments=dict(t_args),
                        rationale=rationale,
                    )
                )
            else:
                raise TypeError(
                    f"Unsupported action specification at index {idx}: {type(item).__name__}."
                )

        self._name: str = name
        self._actions: tuple[PolicyAction, ...] = tuple(normalized)
        self._stop_on_error: bool = bool(stop_on_error)
        self._cursor: int = 0

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        self._cursor = 0

    def next_action(
        self,
        last_tool_result: Mapping[str, Any] | None,
        step_index: int,
    ) -> PolicyAction | None:
        if (
            self._stop_on_error
            and last_tool_result is not None
            and not bool(last_tool_result.get("ok", False))
        ):
            return None
        if self._cursor >= len(self._actions):
            return None
        action = self._actions[self._cursor]
        self._cursor += 1
        return action


class _SafeAgentRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler blocking cross-origin redirects carrying Authorization."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        new_parsed = urllib.parse.urlsplit(newurl)
        new_scheme = new_parsed.scheme.lower()
        if new_scheme not in ("http", "https"):
            try:
                fp.close()
            except Exception:
                pass
            raise AgentRequestError(
                f"Blocked HTTP {code} redirect to unsupported scheme {new_scheme!r}."
            )

        src_origin = _url_origin(req.full_url)
        dst_origin = _url_origin(newurl)
        if _request_has_authorization(req) and src_origin != dst_origin:
            try:
                fp.close()
            except Exception:
                pass
            raise AgentRequestError(
                f"Blocked cross-origin HTTP {code} redirect from "
                f"{_sanitize_url_for_display(req.full_url)} to "
                f"{_sanitize_url_for_display(newurl)} to prevent credential leakage."
            )

        redirect_budget = getattr(req, "_visprobe_budget", None)
        if redirect_budget is not None:
            if not redirect_budget.can_spend(1):
                try:
                    fp.close()
                except Exception:
                    pass
            redirect_budget.spend(1)

        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and redirect_budget is not None:
            setattr(new_req, "_visprobe_budget", redirect_budget)
        return new_req


class LLMAuditPolicy:
    """OpenAI-compatible chat-completions + tool-calling policy using :mod:`urllib`.

    Reads ``VISPROBE_AGENT_API_KEY``, ``VISPROBE_AGENT_BASE_URL``, and
    ``VISPROBE_AGENT_MODEL`` from environment variables unless provided
    explicitly. Enforces a hard ``max_steps`` ceiling, bounded HTTP attempt
    budget, cross-origin redirect protection, and credential scrubbing.

    Never executes live network calls when API credentials are absent. For
    deterministic unit tests, supply ``transport`` (a callable mapping the
    JSON request dict to a chat-completions JSON response dict).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_steps: int = 30,
        max_llm_http_calls: int | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        retry_backoff_s: float = 0.5,
        system_prompt: str = LLM_AUDIT_SYSTEM_PROMPT,
        initial_user_prompt: str = (
            "Begin the multi-tier visual regression audit. First inspect the "
            "audit state using get_audit_state, then proceed strictly via tool calls."
        ),
        transport: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError(f"max_steps must be an int >= 1, got {max_steps!r}.")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise TypeError(f"temperature must be numeric, got {type(temperature).__name__}.")
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError(f"temperature must be finite and >= 0, got {temperature}.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError(f"max_tokens must be an int >= 1, got {max_tokens!r}.")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise TypeError(f"timeout_s must be numeric, got {type(timeout_s).__name__}.")
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s}.")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError(f"max_retries must be an int >= 0, got {max_retries!r}.")
        if isinstance(retry_backoff_s, bool) or not isinstance(retry_backoff_s, (int, float)):
            raise TypeError(
                f"retry_backoff_s must be numeric, got {type(retry_backoff_s).__name__}."
            )
        if not math.isfinite(retry_backoff_s) or retry_backoff_s < 0.0:
            raise ValueError(f"retry_backoff_s must be finite and >= 0, got {retry_backoff_s}.")
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string.")
        if not isinstance(initial_user_prompt, str) or not initial_user_prompt.strip():
            raise ValueError("initial_user_prompt must be a non-empty string.")

        if transport is None:
            resolved_key = os.environ.get(ENV_AGENT_API_KEY) if api_key is None else api_key
            resolved_url = os.environ.get(ENV_AGENT_BASE_URL) if base_url is None else base_url
            resolved_model = os.environ.get(ENV_AGENT_MODEL) if model is None else model

            missing: list[str] = []
            if not isinstance(resolved_key, str) or not resolved_key.strip():
                missing.append(ENV_AGENT_API_KEY)
            if not isinstance(resolved_url, str) or not resolved_url.strip():
                missing.append(ENV_AGENT_BASE_URL)
            if not isinstance(resolved_model, str) or not resolved_model.strip():
                missing.append(ENV_AGENT_MODEL)
            if missing:
                raise AgentConfigurationError(
                    "Missing required agent LLM configuration environment variable(s): "
                    f"{', '.join(missing)}. Set {ENV_AGENT_API_KEY}, "
                    f"{ENV_AGENT_BASE_URL}, and {ENV_AGENT_MODEL} (or use RulePolicy / "
                    "ScriptedPolicy for offline zero-API-key execution)."
                )
            assert isinstance(resolved_key, str)
            assert isinstance(resolved_url, str)
            assert isinstance(resolved_model, str)
        else:
            if not callable(transport):
                raise TypeError("transport must be callable when provided.")
            resolved_key = "mock-transport-key" if api_key is None else api_key
            resolved_url = "https://mock.agent.local/v1" if base_url is None else base_url
            resolved_model = "mock-agent-model" if model is None else model

        cleaned_url = resolved_url.strip()
        try:
            parsed_url = urllib.parse.urlsplit(cleaned_url)
            _ = parsed_url.port
        except ValueError:
            safe_invalid = _sanitize_url_for_display(cleaned_url)
            raise AgentConfigurationError(
                f"Invalid base_url {safe_invalid!r}: must be a valid http(s) URL with host."
            ) from None

        if parsed_url.scheme.lower() not in ("http", "https") or not parsed_url.hostname:
            safe_invalid = _sanitize_url_for_display(cleaned_url)
            raise AgentConfigurationError(
                f"Invalid base_url {safe_invalid!r}: must be an http(s) URL with host."
            )

        self._api_key: str = resolved_key.strip()
        self._base_url: str = cleaned_url
        self._endpoint: str = _build_endpoint_url(cleaned_url)
        self._safe_base_url: str = _sanitize_url_for_display(cleaned_url)
        self._safe_endpoint: str = _sanitize_url_for_display(self._endpoint)
        self._model: str = resolved_model.strip()
        self._max_steps: int = max_steps
        self._max_llm_http_calls: int = (
            max_llm_http_calls
            if max_llm_http_calls is not None
            else max_steps * (max_retries + 1) + 4
        )
        if (
            isinstance(self._max_llm_http_calls, bool)
            or not isinstance(self._max_llm_http_calls, int)
            or self._max_llm_http_calls < 1
        ):
            raise ValueError(
                f"max_llm_http_calls must be an int >= 1, got {self._max_llm_http_calls!r}."
            )

        self._temperature: float = float(temperature)
        self._max_tokens: int = max_tokens
        self._timeout_s: float = float(timeout_s)
        self._max_retries: int = max_retries
        self._retry_backoff_s: float = float(retry_backoff_s)
        self._system_prompt: str = system_prompt
        self._initial_user_prompt: str = initial_user_prompt
        self._transport: Callable[[dict[str, Any]], Mapping[str, Any]] | None = transport
        self._sleep: Callable[[float], None] = time.sleep if sleep_fn is None else sleep_fn
        self._opener: urllib.request.OpenerDirector = urllib.request.build_opener(
            _SafeAgentRedirectHandler()
        )
        self._raw_query_suffix: str = f"?{parsed_url.query}" if parsed_url.query else ""
        self._raw_userinfo_prefix: str = (
            f"{parsed_url.netloc.rsplit('@', 1)[0]}@" if "@" in parsed_url.netloc else ""
        )
        self._secrets_to_scrub: tuple[str, ...] = self._collect_secrets(parsed_url)
        self._max_secret_len: int = max((len(s) for s in self._secrets_to_scrub), default=0)

        self._http_budget: BudgetGuard = BudgetGuard(limit=self._max_llm_http_calls)
        self._messages: list[dict[str, Any]] = []
        self._pending_calls: deque[tuple[str, PolicyAction]] = deque()
        self._active_call: tuple[str, str] | None = None
        self._non_tool_nudges: int = 0
        self._llm_turns: int = 0
        self.reset()

    def _collect_secrets(self, parsed_url: urllib.parse.SplitResult) -> tuple[str, ...]:
        candidates: set[str] = {self._api_key}
        quoted_key = urllib.parse.quote(self._api_key, safe="")
        if quoted_key:
            candidates.add(quoted_key)
        if parsed_url.password:
            candidates.add(parsed_url.password)
            unquoted_pw = urllib.parse.unquote(parsed_url.password)
            if unquoted_pw:
                candidates.add(unquoted_pw)
        if parsed_url.query:
            candidates.add(parsed_url.query)
            for qk, qv in urllib.parse.parse_qsl(parsed_url.query, keep_blank_values=False):
                qk_lower = qk.lower()
                is_sensitive = any(sub in qk_lower for sub in _SENSITIVE_QUERY_KEY_SUBSTRINGS)
                if (is_sensitive and len(qv) >= 4) or len(qv) >= 8:
                    candidates.add(qv)
                    quoted_v = urllib.parse.quote(qv, safe="")
                    if quoted_v:
                        candidates.add(quoted_v)
        filtered = [c for c in candidates if c]
        filtered.sort(key=len, reverse=True)
        return tuple(filtered)

    def _scrub_text(self, text: str) -> str:
        if not text:
            return text
        cleaned = text
        if self._endpoint != self._safe_endpoint and self._endpoint in cleaned:
            cleaned = cleaned.replace(self._endpoint, self._safe_endpoint)
        if self._base_url != self._safe_base_url and self._base_url in cleaned:
            cleaned = cleaned.replace(self._base_url, self._safe_base_url)
        if self._raw_userinfo_prefix and self._raw_userinfo_prefix in cleaned:
            cleaned = cleaned.replace(self._raw_userinfo_prefix, "[REDACTED]@")
        if self._raw_query_suffix and self._raw_query_suffix in cleaned:
            cleaned = cleaned.replace(self._raw_query_suffix, "")
        for secret in self._secrets_to_scrub:
            cleaned = _scrub_secret(cleaned, secret)
        cleaned = _AUTH_BEARER_RE.sub(r"\1[REDACTED]", cleaned)
        cleaned = redact_sensitive_text(cleaned, extra_secrets=runtime_env_secrets())
        return cleaned

    def _scrub_value(self, value: Any) -> Any:
        if isinstance(value, str):
            return self._scrub_text(value)
        if isinstance(value, Mapping):
            return {
                (self._scrub_text(k) if isinstance(k, str) else k): self._scrub_value(v)
                for k, v in value.items()
            }
        if isinstance(value, list):
            return [self._scrub_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._scrub_value(item) for item in value)
        return value

    def __repr__(self) -> str:
        return (
            f"LLMAuditPolicy(base_url={self._safe_base_url!r}, "
            f"model={self._model!r}, max_steps={self._max_steps!r})"
        )

    @property
    def name(self) -> str:
        return f"LLMAuditPolicy({self._model})"

    @property
    def max_steps(self) -> int:
        return self._max_steps

    @property
    def llm_turns(self) -> int:
        return self._llm_turns

    @property
    def http_budget(self) -> BudgetGuard:
        return self._http_budget

    def reset(self) -> None:
        self._http_budget = BudgetGuard(limit=self._max_llm_http_calls)
        self._messages = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": self._initial_user_prompt},
        ]
        self._pending_calls.clear()
        self._active_call = None
        self._non_tool_nudges = 0
        self._llm_turns = 0

    def _call_chat_completions(self, payload: dict[str, Any]) -> Mapping[str, Any]:
        if self._transport is not None:
            if not self._http_budget.try_spend(1):
                raise AgentRequestError("Agent LLM call budget exhausted.")
            resp = self._transport(payload)
            if not isinstance(resp, Mapping):
                raise AgentRequestError(
                    f"Mock transport returned non-mapping response: {type(resp).__name__}."
                )
            return resp

        body_bytes = json.dumps(payload, ensure_ascii=True).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        total_attempts = self._max_retries + 1
        last_error = "Unknown error"

        for attempt in range(total_attempts):
            try:
                self._http_budget.spend(1)
            except BudgetExceededError as exc:
                raise AgentRequestError(str(exc)) from None

            request = urllib.request.Request(
                url=self._endpoint,
                data=body_bytes,
                headers=headers,
                method="POST",
            )
            setattr(request, "_visprobe_budget", self._http_budget)

            try:
                with self._opener.open(request, timeout=self._timeout_s) as response:
                    resp_bytes = response.read()
            except BudgetExceededError as exc:
                raise AgentRequestError(str(exc)) from None
            except urllib.error.HTTPError as exc:
                status = exc.code
                safe_detail = ""
                try:
                    err_body = exc.read(_MAX_ERROR_BODY_READ_BYTES + 1)
                    if isinstance(err_body, (bytes, bytearray)):
                        was_capped = len(err_body) > _MAX_ERROR_BODY_READ_BYTES
                        decoded = err_body[:_MAX_ERROR_BODY_READ_BYTES].decode(
                            "utf-8", errors="replace"
                        )
                        if was_capped and self._max_secret_len > 0:
                            trim = min(len(decoded), self._max_secret_len)
                            decoded = decoded[:-trim] if trim > 0 else decoded
                        safe_detail = self._scrub_text(decoded).strip()[:500]
                except Exception:
                    safe_detail = ""
                finally:
                    try:
                        exc.close()
                    except Exception:
                        pass

                last_error = f"HTTP {status} from {self._safe_endpoint}" + (
                    f": {safe_detail}" if safe_detail else ""
                )
                if status in RETRYABLE_HTTP_STATUSES and attempt < self._max_retries:
                    if not self._http_budget.can_spend(1):
                        raise AgentRequestError("Agent LLM call budget exhausted before retry.") from None
                    delay = self._retry_backoff_s * (2**attempt)
                    if delay > 0.0:
                        self._sleep(delay)
                    continue
                raise AgentRequestError(last_error) from None
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
            ) as exc:
                safe_reason = self._scrub_text(str(exc))
                last_error = f"Network error calling {self._safe_endpoint}: {safe_reason}"
                if attempt < self._max_retries:
                    if not self._http_budget.can_spend(1):
                        raise AgentRequestError("Agent LLM call budget exhausted before retry.") from None
                    delay = self._retry_backoff_s * (2**attempt)
                    if delay > 0.0:
                        self._sleep(delay)
                    continue
                raise AgentRequestError(
                    f"Failed after {total_attempts} attempt(s): {last_error}"
                ) from None

            try:
                parsed = json.loads(resp_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                safe_exc = self._scrub_text(str(exc))
                raise AgentRequestError(
                    f"Invalid JSON response from {self._safe_endpoint}: {safe_exc}"
                ) from None

            if not isinstance(parsed, Mapping):
                raise AgentRequestError(
                    f"Malformed response from {self._safe_endpoint}: expected JSON object."
                )
            return parsed

        raise AgentRequestError(f"Failed after {total_attempts} attempt(s): {last_error}")

    def _parse_tool_calls(
        self,
        response: Mapping[str, Any],
    ) -> tuple[dict[str, Any], list[tuple[str, PolicyAction]]]:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AgentRequestError("Malformed LLM response: missing non-empty 'choices'.")
        first = choices[0]
        if not isinstance(first, Mapping):
            raise AgentRequestError("Malformed LLM response: choices[0] is not an object.")
        message = first.get("message")
        if not isinstance(message, Mapping):
            raise AgentRequestError("Malformed LLM response: missing 'message' object.")

        assistant_msg: dict[str, Any] = {"role": "assistant"}
        raw_content = message.get("content")
        if isinstance(raw_content, str):
            assistant_msg["content"] = self._scrub_text(raw_content)
        else:
            assistant_msg["content"] = None

        raw_tool_calls = message.get("tool_calls")
        if not raw_tool_calls:
            return assistant_msg, []
        if not isinstance(raw_tool_calls, list):
            raise AgentRequestError("Malformed LLM response: 'tool_calls' must be a list.")

        sanitized_tool_calls: list[dict[str, Any]] = []
        actions: list[tuple[str, PolicyAction]] = []
        rationale = assistant_msg["content"] or ""
        for idx, tc in enumerate(raw_tool_calls):
            if not isinstance(tc, Mapping):
                raise AgentRequestError(
                    f"Malformed LLM response: tool_calls[{idx}] is not an object."
                )
            raw_call_id = tc.get("id")
            call_id = self._scrub_text(
                str(raw_call_id) if raw_call_id else f"call_{self._llm_turns}_{idx}"
            )
            fn = tc.get("function")
            if not isinstance(fn, Mapping):
                raise AgentRequestError(
                    f"Malformed LLM response: tool_calls[{idx}] missing 'function'."
                )
            raw_fn_name = fn.get("name")
            fn_name = self._scrub_text(
                raw_fn_name if isinstance(raw_fn_name, str) else str(raw_fn_name)
            )
            fn_args_raw = fn.get("arguments", {})
            sanitized_args_for_msg: Any
            if isinstance(fn_args_raw, str):
                if fn_args_raw.strip():
                    try:
                        decoded_args = json.loads(fn_args_raw)
                    except json.JSONDecodeError:
                        scrubbed_raw = self._scrub_text(fn_args_raw)
                        # Pass malformed JSON marker so dispatch_tool returns INVALID_ARGUMENTS.
                        parsed_args: dict[str, Any] = {"__invalid_json__": scrubbed_raw}
                        sanitized_args_for_msg = scrubbed_raw
                    else:
                        scrubbed_decoded = self._scrub_value(decoded_args)
                        if isinstance(scrubbed_decoded, dict):
                            parsed_args = scrubbed_decoded
                        else:
                            parsed_args = {"__invalid_arguments__": scrubbed_decoded}
                        sanitized_args_for_msg = json.dumps(
                            scrubbed_decoded, ensure_ascii=True
                        )
                else:
                    parsed_args = {}
                    sanitized_args_for_msg = fn_args_raw
            elif isinstance(fn_args_raw, Mapping):
                scrubbed_mapping = self._scrub_value(dict(fn_args_raw))
                parsed_args = scrubbed_mapping
                sanitized_args_for_msg = copy.deepcopy(scrubbed_mapping)
            else:
                scrubbed_other = self._scrub_value(fn_args_raw)
                parsed_args = {"__invalid_arguments__": scrubbed_other}
                sanitized_args_for_msg = copy.deepcopy(scrubbed_other)

            sanitized_tc = self._scrub_value(dict(tc))
            if "id" in sanitized_tc or raw_call_id:
                sanitized_tc["id"] = call_id
            sanitized_fn = self._scrub_value(dict(fn))
            sanitized_fn["name"] = fn_name
            sanitized_fn["arguments"] = sanitized_args_for_msg
            sanitized_tc["function"] = sanitized_fn
            sanitized_tool_calls.append(sanitized_tc)

            actions.append(
                (
                    call_id,
                    PolicyAction(
                        tool_name=fn_name,
                        arguments=copy.deepcopy(parsed_args),
                        rationale=rationale,
                    ),
                )
            )
        assistant_msg["tool_calls"] = sanitized_tool_calls
        return assistant_msg, actions

    def next_action(
        self,
        last_tool_result: Mapping[str, Any] | None,
        step_index: int,
    ) -> PolicyAction | None:
        if last_tool_result is not None and self._active_call is not None:
            call_id, tool_name = self._active_call
            scrubbed_result = self._scrub_value(dict(last_tool_result))
            self._messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "name": tool_name,
                    "content": json.dumps(scrubbed_result, ensure_ascii=True),
                }
            )
            self._active_call = None

        if step_index >= self._max_steps:
            return None

        if self._pending_calls:
            call_id, action = self._pending_calls.popleft()
            self._active_call = (call_id, action.tool_name)
            return action

        max_nudges = 2
        while True:
            if not self._http_budget.can_spend(1):
                return None

            payload: dict[str, Any] = {
                "model": self._model,
                "temperature": self._temperature,
                "max_tokens": self._max_tokens,
                "messages": list(self._messages),
                "tools": get_tool_schemas(),
                "tool_choice": "auto",
            }
            response = self._call_chat_completions(payload)
            self._llm_turns += 1
            assistant_msg, parsed_calls = self._parse_tool_calls(response)
            self._messages.append(assistant_msg)

            if parsed_calls:
                self._non_tool_nudges = 0
                for item in parsed_calls:
                    self._pending_calls.append(item)
                call_id, action = self._pending_calls.popleft()
                self._active_call = (call_id, action.tool_name)
                return action

            # LLM replied with plain text instead of calling a tool: enforce tool-only guardrail.
            self._non_tool_nudges += 1
            if self._non_tool_nudges > max_nudges:
                return None
            self._messages.append(
                {
                    "role": "user",
                    "content": (
                        "Guardrail reminder: You can only act through the 6 provided "
                        "tools and cannot declare verdicts in plain text. Call a tool "
                        "(or call finalize_audit when permitted)."
                    ),
                }
            )
