"""End-to-end tests for RulePolicy, ScriptedPolicy, ScriptedAgentPolicy, LLMAuditPolicy, and run_agent."""

from __future__ import annotations

import io
import json
import os
import unittest
import urllib.error
import urllib.request
from typing import Any
from unittest.mock import patch

from visprobe.agent.policies import (
    ENV_AGENT_API_KEY,
    ENV_AGENT_BASE_URL,
    ENV_AGENT_MODEL,
    LLM_AUDIT_SYSTEM_PROMPT,
    AgentConfigurationError,
    AgentRequestError,
    LLMAuditPolicy,
    PolicyAction,
    RulePolicy,
    ScriptedAgentPolicy,
    ScriptedPolicy,
    check_agent_env,
)
from visprobe.agent.runner import format_agent_run, run_agent
from visprobe.audit.session import AuditSession
from visprobe.demo_data import generate_synthetic_frozen_records
from visprobe.experiments.baselines import (
    DEFAULT_CHECKPOINTS,
    DEFAULT_MULTI_TIER_ALPHAS,
    DEFAULT_TIER_ORDER,
)


def _build_session(
    *,
    call_budget: int = 600,
    seed: int = 42,
    baseline_accuracy: float = 0.85,
) -> AuditSession:
    records = generate_synthetic_frozen_records(
        population_size=400,
        seed=42,
        baseline_accuracy=baseline_accuracy,
    )
    return AuditSession(
        records,
        tier_checkpoints=DEFAULT_CHECKPOINTS,
        tier_alpha_allocations=DEFAULT_MULTI_TIER_ALPHAS,
        tolerance=0.05,
        global_alpha=0.05,
        call_budget=call_budget,
        seed=seed,
        data_source="SYNTHETIC",
        tier_order=DEFAULT_TIER_ORDER,
    )


class TestRuleAndScriptedPolicies(unittest.TestCase):
    """Verify RulePolicy, ScriptedAgentPolicy, and ScriptedPolicy end-to-end."""

    def test_rule_policy_end_to_end_full_audit(self) -> None:
        session = _build_session(call_budget=600, seed=42)
        run = run_agent(RulePolicy(health_check_size=20, inspect_limit=5), session)

        self.assertTrue(run["finalized"])
        self.assertEqual(run["stop_reason"], "finalized")
        self.assertEqual(run["guardrail_rejections"], 0)
        self.assertGreater(run["total_steps"], 5)

        report = run["report"]
        self.assertIsNotNone(report)
        assert report is not None
        self.assertEqual(report["tiers"]["256px"]["decision"], "PASS")
        self.assertEqual(report["tiers"]["128px"]["decision"], "INCONCLUSIVE")
        self.assertEqual(report["tiers"]["96px"]["decision"], "INCONCLUSIVE")
        self.assertEqual(report["tiers"]["96px"]["stopped_reason"], "budget_exhausted_unvisited")
        self.assertEqual(report["recommended_most_aggressive_safe_tier"], "256px")
        self.assertLessEqual(report["call_accounting"]["budget_used"], 600)
        self.assertGreater(report["call_accounting"]["cache_hits"], 0)
        self.assertLessEqual(report["alpha_ledger"]["total_spent"], 0.05 + 1e-12)

        # Ensure all 6 tools were exercised cleanly and transcript is JSON-serializable.
        called_tools = set(run["tool_call_counts"].keys())
        self.assertIn("get_audit_state", called_tools)
        self.assertIn("run_health_check", called_tools)
        self.assertIn("sample_next_checkpoint", called_tools)
        self.assertIn("evaluate_checkpoint", called_tools)
        self.assertIn("inspect_regressions", called_tools)
        self.assertIn("finalize_audit", called_tools)
        json.dumps(run)

        rendered = format_agent_run(run)
        self.assertIn("RulePolicy", rendered)
        self.assertIn("Final Engine Verdicts", rendered)

    def test_rule_policy_full_three_tier_pass_and_fail_with_sufficient_budget(self) -> None:
        # With sufficient budget and strong degradation on 96px (12% regressions),
        # all 3 tiers complete with PASS on 256px and FAIL on 96px.
        records = generate_synthetic_frozen_records(
            population_size=400,
            seed=42,
            tier_regression_rates={"256px": 0.005, "128px": 0.03, "96px": 0.12},
            tier_recovery_rates={"256px": 0.005, "128px": 0.015, "96px": 0.03},
        )
        session = AuditSession(
            records,
            tier_checkpoints=DEFAULT_CHECKPOINTS,
            tier_alpha_allocations=DEFAULT_MULTI_TIER_ALPHAS,
            tolerance=0.05,
            global_alpha=0.05,
            call_budget=800,
            seed=42,
            data_source="SYNTHETIC",
            tier_order=DEFAULT_TIER_ORDER,
        )
        run = run_agent(RulePolicy(health_check_size=20, inspect_limit=5), session)
        self.assertTrue(run["finalized"])
        self.assertEqual(run["guardrail_rejections"], 0)
        report = run["report"]
        assert report is not None
        self.assertEqual(report["tiers"]["256px"]["decision"], "PASS")
        self.assertEqual(report["tiers"]["96px"]["decision"], "FAIL")
        self.assertGreater(report["tiers"]["96px"]["n_sampled"], 0)
        self.assertLessEqual(report["alpha_ledger"]["total_spent"], 0.05 + 1e-12)

    def test_rule_policy_tight_budget_finalizes_honestly_with_inconclusive(self) -> None:
        # Budget 400 covers 256px through n=200 (PASS), leaving 0 calls for 128px/96px.
        session = _build_session(call_budget=400, seed=42)
        run = run_agent(RulePolicy(health_check_size=20, inspect_limit=5), session)

        self.assertTrue(run["finalized"])
        self.assertEqual(run["guardrail_rejections"], 0)
        report = run["report"]
        assert report is not None
        self.assertLessEqual(report["call_accounting"]["budget_used"], 400)
        self.assertEqual(report["tiers"]["256px"]["decision"], "PASS")
        self.assertEqual(report["tiers"]["128px"]["decision"], "INCONCLUSIVE")
        self.assertEqual(report["tiers"]["96px"]["decision"], "INCONCLUSIVE")

    def test_rule_policy_aborts_on_unhealthy_environment(self) -> None:
        session = _build_session(call_budget=600, seed=42, baseline_accuracy=0.30)
        run = run_agent(RulePolicy(health_check_size=20, inspect_limit=5), session)

        self.assertTrue(run["finalized"])
        self.assertEqual(run["guardrail_rejections"], 0)
        report = run["report"]
        assert report is not None
        self.assertEqual(report["health_check"]["status"], "UNHEALTHY")
        self.assertEqual(report["call_accounting"]["budget_used"], 20)
        for tid in DEFAULT_TIER_ORDER:
            self.assertEqual(report["tiers"][tid]["decision"], "INCONCLUSIVE")

    def test_scripted_agent_policy_middle_out_end_to_end(self) -> None:
        session = _build_session(call_budget=600, seed=42)
        run = run_agent(ScriptedAgentPolicy(health_check_size=20, inspect_limit=5), session)

        self.assertTrue(run["finalized"])
        self.assertEqual(run["guardrail_rejections"], 0)
        # First sampled tier must be the middle tier (128px).
        sampled_tiers = [
            step["arguments"]["tier_id"]
            for step in run["transcript"]
            if step["tool_name"] == "sample_next_checkpoint"
        ]
        self.assertGreater(len(sampled_tiers), 0)
        self.assertEqual(sampled_tiers[0], "128px")

    def test_scripted_policy_records_guardrail_rejections_and_completes(self) -> None:
        session = _build_session(call_budget=200, seed=42)
        script = ScriptedPolicy(
            [
                PolicyAction("get_audit_state", {}),
                # Deliberate guardrail violations to verify runner records them safely:
                ("inspect_regressions", {"tier_id": "256px", "limit": 3}),  # unsampled!
                ("finalize_audit", {"summary_notes": "too early"}),  # premature!
                ("sample_next_checkpoint", {"tier_id": "256px"}),
                ("sample_next_checkpoint", {"tier_id": "256px"}),  # pending eval!
                ("evaluate_checkpoint", {"tier_id": "256px"}),
                ("evaluate_checkpoint", {"tier_id": "256px"}),  # duplicate eval!
                ("finalize_audit", {"summary_notes": "budget exhausted after 256px"}),
            ]
        )
        run = run_agent(script, session)
        self.assertTrue(run["finalized"])
        self.assertEqual(run["guardrail_rejections"], 4)
        error_codes = [
            step["error_code"] for step in run["transcript"] if not step["ok"]
        ]
        self.assertEqual(
            error_codes,
            [
                "NO_SAMPLED_ITEMS",
                "PREMATURE_FINALIZE",
                "PENDING_EVALUATION",
                "DUPLICATE_EVALUATION",
            ],
        )


class TestLLMAuditPolicy(unittest.TestCase):
    """Verify LLMAuditPolicy env checks, mock tool-calling loop, guardrails, and security."""

    def test_missing_env_vars_raise_clear_error_without_leaking_key(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(
                check_agent_env(),
                [ENV_AGENT_API_KEY, ENV_AGENT_BASE_URL, ENV_AGENT_MODEL],
            )
            with self.assertRaises(AgentConfigurationError) as ctx:
                LLMAuditPolicy()
            msg = str(ctx.exception)
            self.assertIn(ENV_AGENT_API_KEY, msg)
            self.assertIn(ENV_AGENT_BASE_URL, msg)
            self.assertIn(ENV_AGENT_MODEL, msg)

        secret = "sk-agent-secret-do-not-leak"
        with patch.dict(os.environ, {ENV_AGENT_API_KEY: secret}, clear=True):
            with self.assertRaises(AgentConfigurationError) as ctx2:
                LLMAuditPolicy()
            self.assertNotIn(secret, str(ctx2.exception))
            self.assertIn(ENV_AGENT_BASE_URL, str(ctx2.exception))
            self.assertIn(ENV_AGENT_MODEL, str(ctx2.exception))

    def test_system_prompt_documents_guardrails_and_inconclusive(self) -> None:
        self.assertIn("INCONCLUSIVE", LLM_AUDIT_SYSTEM_PROMPT)
        self.assertIn("first-class", LLM_AUDIT_SYSTEM_PROMPT)
        for tool_name in (
            "get_audit_state",
            "run_health_check",
            "sample_next_checkpoint",
            "evaluate_checkpoint",
            "inspect_regressions",
            "finalize_audit",
        ):
            self.assertIn(tool_name, LLM_AUDIT_SYSTEM_PROMPT)

    def test_mock_transport_tool_calling_loop_and_plain_text_nudge(self) -> None:
        session = _build_session(call_budget=200, seed=42)
        seen_payloads: list[dict[str, Any]] = []

        # Simulated LLM turns:
        # Turn 0: replies plain text trying to bypass tools -> policy MUST nudge, not accept!
        # Turn 1: calls get_audit_state
        # Turn 2: calls sample_next_checkpoint("256px")
        # Turn 3: calls evaluate_checkpoint("256px")
        # Turn 4: calls finalize_audit(...)
        scripted_responses = [
            {"choices": [{"message": {"role": "assistant", "content": "I declare PASS!"}}]},
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Checking state first.",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "get_audit_state", "arguments": "{}"},
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Sampling 256px.",
                            "tool_calls": [
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "sample_next_checkpoint",
                                        "arguments": json.dumps({"tier_id": "256px"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Evaluating 256px.",
                            "tool_calls": [
                                {
                                    "id": "call_3",
                                    "type": "function",
                                    "function": {
                                        "name": "evaluate_checkpoint",
                                        "arguments": json.dumps({"tier_id": "256px"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Budget exhausted for other tiers; finalizing.",
                            "tool_calls": [
                                {
                                    "id": "call_4",
                                    "type": "function",
                                    "function": {
                                        "name": "finalize_audit",
                                        "arguments": json.dumps(
                                            {"summary_notes": "256px PASS; budget exhausted."}
                                        ),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        ]
        idx = {"i": 0}

        def mock_transport(payload: dict[str, Any]) -> dict[str, Any]:
            seen_payloads.append(payload)
            resp = scripted_responses[idx["i"]]
            idx["i"] += 1
            return resp

        policy = LLMAuditPolicy(transport=mock_transport, max_steps=10)
        run = run_agent(policy, session)

        self.assertTrue(run["finalized"])
        self.assertEqual(run["guardrail_rejections"], 0)
        self.assertEqual(run["total_steps"], 4)
        self.assertEqual(policy.llm_turns, 5)  # 1 plain-text nudge + 4 tool calls
        self.assertEqual(len(seen_payloads[0]["tools"]), 6)
        # At budget=200 under multi-tier alpha_0=0.0025, cp=0 yields CONTINUE then
        # finalize resolves honestly to INCONCLUSIVE due to budget exhaustion.
        self.assertEqual(run["report"]["tiers"]["256px"]["decision"], "INCONCLUSIVE")
        self.assertEqual(run["report"]["tiers"]["256px"]["stopped_reason"], "budget_exhausted")
        self.assertEqual(run["report"]["tiers"]["128px"]["decision"], "INCONCLUSIVE")
        self.assertEqual(run["report"]["tiers"]["128px"]["stopped_reason"], "budget_exhausted_unvisited")

    def test_max_steps_hard_limit_enforced(self) -> None:
        session = _build_session(call_budget=600, seed=42)

        def infinite_state_transport(payload: dict[str, Any]) -> dict[str, Any]:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_loop",
                                    "type": "function",
                                    "function": {"name": "get_audit_state", "arguments": "{}"},
                                }
                            ],
                        }
                    }
                ]
            }

        policy = LLMAuditPolicy(transport=infinite_state_transport, max_steps=3)
        run = run_agent(policy, session, max_steps=20)
        self.assertFalse(run["finalized"])
        self.assertEqual(run["total_steps"], 3)
        self.assertEqual(run["stop_reason"], "policy_halted")

    def test_urllib_http_error_scrubs_secrets_and_blocks_cross_origin_redirect(self) -> None:
        secret = "sk-agent-super-secret-token-999"
        policy = LLMAuditPolicy(
            api_key=secret,
            base_url="https://user:urlpass@agent.example.test/v1?token=qsecret99",
            model="gpt-mock",
            max_retries=0,
        )
        self.assertNotIn(secret, repr(policy))
        self.assertNotIn("urlpass", repr(policy))
        self.assertNotIn("qsecret99", repr(policy))

        # 1) HTTP 500 echoing secret across truncation boundary MUST be scrubbed.
        err_body = ("x" * 490 + secret + " urlpass qsecret99").encode("utf-8")

        def fail_http(req: object, timeout: float = 0.0) -> object:
            raise urllib.error.HTTPError(
                getattr(req, "full_url", "https://agent.example.test/v1/chat/completions"),
                500,
                "Server Error",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(err_body),
            )

        with patch.object(urllib.request.OpenerDirector, "open", side_effect=fail_http):
            with self.assertRaises(AgentRequestError) as ctx:
                policy.next_action(None, 0)
        msg = str(ctx.exception)
        self.assertNotIn(secret, msg)
        self.assertNotIn("sk-agent-", msg)
        self.assertNotIn("urlpass", msg)
        self.assertNotIn("qsecret99", msg)

        # 2) Cross-origin redirect with Authorization header MUST be blocked.
        policy.reset()
        req = urllib.request.Request(
            url="https://agent.example.test/v1/chat/completions",
            headers={"Authorization": f"Bearer {secret}"},
            method="POST",
        )
        handler = policy._opener.handle_error["http"][302][0]  # _SafeAgentRedirectHandler
        with self.assertRaises(AgentRequestError) as redir_ctx:
            handler.redirect_request(
                req,
                io.BytesIO(b""),
                302,
                "Found",
                {},
                "https://evil.other.test/steal",
            )
        self.assertIn("cross-origin", str(redir_ctx.exception).lower())
        self.assertNotIn(secret, str(redir_ctx.exception))

    def test_llm_tool_call_arguments_and_raw_tool_calls_are_redacted(self) -> None:
        session = _build_session(call_budget=200, seed=42)
        api_secret = "sk-agent-tool-secret-777"
        url_pass = "urlpass77"
        query_secret = "qsecret77"
        bearer_secret = "header_bearer_secret_888"
        nested_bearer = "nested_bearer_token_999"
        raw_url = f"https://user:{url_pass}@agent.example.test/v1?token={query_secret}"

        # Include a unicode-escaped variant of the API key inside JSON string arguments
        # to ensure decoding happens before redaction.
        escaped_key_json = (
            '{"summary_notes": "Completed with \\u0073k-agent-tool-secret-777 '
            f'and {api_secret} and {raw_url} and Authorization: Bearer {bearer_secret}"'
            "}"
        )

        scripted_responses = [
            # Turn 0: secret in assistant content, nested dict/list/key tool args, malformed JSON arg, plus valid call.
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"Rationale leaking {api_secret} and {url_pass}",
                            "tool_calls": [
                                {
                                    "id": f"call_bad_{api_secret}",
                                    "type": "function",
                                    "function": {
                                        "name": "sample_next_checkpoint",
                                        "arguments": json.dumps(
                                            {
                                                "tier_id": "256px",
                                                api_secret: f"Bearer {nested_bearer}",
                                                "nested": [
                                                    {"k": api_secret, "p": url_pass},
                                                    query_secret,
                                                ],
                                            }
                                        ),
                                    },
                                },
                                {
                                    "id": "call_malformed",
                                    "type": "function",
                                    "function": {
                                        "name": "sample_next_checkpoint",
                                        "arguments": f"{{broken {api_secret} {url_pass}",
                                    },
                                },
                                {
                                    "id": "call_ok_sample",
                                    "type": "function",
                                    "function": {
                                        "name": "sample_next_checkpoint",
                                        "arguments": json.dumps({"tier_id": "256px"}),
                                    },
                                },
                            ],
                        }
                    }
                ]
            },
            # Turn 1: evaluate 256px
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Evaluating 256px.",
                            "tool_calls": [
                                {
                                    "id": "call_eval",
                                    "type": "function",
                                    "function": {
                                        "name": "evaluate_checkpoint",
                                        "arguments": json.dumps({"tier_id": "256px"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
            # Turn 2: finalize with secrets in summary_notes (both literal and unicode-escaped).
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"Finalizing ({api_secret}).",
                            "tool_calls": [
                                {
                                    "id": "call_fin",
                                    "type": "function",
                                    "function": {
                                        "name": "finalize_audit",
                                        "arguments": escaped_key_json,
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        ]
        idx = {"i": 0}

        def mock_transport(payload: dict[str, Any]) -> dict[str, Any]:
            resp = scripted_responses[idx["i"]]
            idx["i"] += 1
            return resp

        policy = LLMAuditPolicy(
            api_key=api_secret,
            base_url=raw_url,
            model="gpt-mock",
            transport=mock_transport,
            max_steps=10,
        )
        run = run_agent(policy, session)

        self.assertTrue(run["finalized"])
        self.assertEqual(run["guardrail_rejections"], 2)

        run_serialized = json.dumps(run)
        rendered = format_agent_run(run)
        messages_serialized = json.dumps(policy._messages)
        report = run["report"]
        assert report is not None
        summary_notes = report["agent_summary_notes"]

        for forbidden in (
            api_secret,
            url_pass,
            query_secret,
            bearer_secret,
            nested_bearer,
        ):
            self.assertNotIn(forbidden, run_serialized)
            self.assertNotIn(forbidden, rendered)
            self.assertNotIn(forbidden, messages_serialized)
            self.assertNotIn(forbidden, summary_notes)

        self.assertIn("[REDACTED]", summary_notes)

    def test_llm_tool_call_dict_arguments_and_opaque_api_key_redacted(self) -> None:
        session = _build_session(call_budget=200, seed=42)
        opaque_secret = "opaque-custom-token-998877"

        scripted_responses = [
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"Using {opaque_secret}",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "sample_next_checkpoint",
                                        "arguments": {"tier_id": "256px"},
                                    },
                                },
                                {
                                    "id": "call_2",
                                    "type": "function",
                                    "function": {
                                        "name": "evaluate_checkpoint",
                                        "arguments": {"tier_id": "256px"},
                                    },
                                },
                                {
                                    "id": "call_3",
                                    "type": "function",
                                    "function": {
                                        "name": "finalize_audit",
                                        "arguments": {
                                            "summary_notes": f"Final note with {opaque_secret}",
                                        },
                                    },
                                },
                            ],
                        }
                    }
                ]
            }
        ]
        idx = {"i": 0}

        def mock_transport(payload: dict[str, Any]) -> dict[str, Any]:
            resp = scripted_responses[idx["i"]]
            idx["i"] += 1
            return resp

        policy = LLMAuditPolicy(
            api_key=opaque_secret,
            base_url="https://agent.example.test/v1",
            model="gpt-mock",
            transport=mock_transport,
            max_steps=10,
        )
        run = run_agent(policy, session)

        self.assertTrue(run["finalized"])
        self.assertNotIn(opaque_secret, json.dumps(run))
        self.assertNotIn(opaque_secret, json.dumps(policy._messages))
        assert run["report"] is not None
        self.assertNotIn(opaque_secret, run["report"]["agent_summary_notes"])
        self.assertIn("[REDACTED]", run["report"]["agent_summary_notes"])

    def test_runner_and_session_redact_env_and_pattern_secrets(self) -> None:
        session = _build_session(call_budget=200, seed=42)
        env_secret = "opaque-env-agent-key-555"
        sk_secret = "sk-pattern-leak-123456"
        bearer_secret = "bearer_pattern_secret_789"
        script = ScriptedPolicy(
            [
                ("sample_next_checkpoint", {"tier_id": "256px"}),
                ("evaluate_checkpoint", {"tier_id": "256px"}),
                (
                    "finalize_audit",
                    {
                        "summary_notes": (
                            f"Audit done ({env_secret}, {sk_secret}, "
                            f"Bearer {bearer_secret})"
                        )
                    },
                ),
            ]
        )
        with patch.dict(os.environ, {ENV_AGENT_API_KEY: env_secret}, clear=False):
            run = run_agent(script, session)

        self.assertTrue(run["finalized"])
        serialized = json.dumps(run)
        rendered = format_agent_run(run)
        assert run["report"] is not None
        for forbidden in (env_secret, sk_secret, bearer_secret):
            self.assertNotIn(forbidden, serialized)
            self.assertNotIn(forbidden, rendered)
            self.assertNotIn(forbidden, run["report"]["agent_summary_notes"])


if __name__ == "__main__":
    unittest.main()
