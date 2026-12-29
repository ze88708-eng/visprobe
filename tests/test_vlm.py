"""Unit tests for visprobe.clients.vlm (mocked network, zero live API calls)."""

from __future__ import annotations

import base64
import io
import json
import os
import unittest
import urllib.error
import urllib.request
from typing import Any
from unittest.mock import patch

from visprobe.clients.vlm import (
    ENV_API_KEY,
    ENV_BASE_URL,
    ENV_MODEL,
    MockVLMClient,
    OpenAICompatibleClient,
    VLMClient,
    VLMClientError,
    VLMConfigurationError,
    VLMRequestError,
    check_vlm_env,
    parse_yes_no,
    prompt_sha256,
)


class _FakeHTTPResponse:
    """Minimal context-manager stub mimicking urllib HTTPResponse."""

    def __init__(self, payload: dict[str, Any] | bytes) -> None:
        if isinstance(payload, bytes):
            self._data = payload
        else:
            self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class TestParseYesNo(unittest.TestCase):
    """Verify robust Yes/No parsing and explicit None on invalid outputs."""

    def test_valid_yes_cases(self) -> None:
        yes_cases = [
            "Yes",
            "yes",
            "YES",
            "  Yes.  ",
            "Yes!",
            "**Yes**.",
            '"Yes"',
            "(Yes)",
            "Yes, there is a dog in the picture.",
            "Yes - I can see a bicycle.",
            "Yes: clearly visible.",
            "Yes\nThe image contains a cat.",
            "Answer: Yes",
            "Answer: **Yes**.",
        ]
        for text in yes_cases:
            with self.subTest(text=text):
                self.assertIs(parse_yes_no(text), True)

    def test_valid_no_cases(self) -> None:
        no_cases = [
            "No",
            "no",
            "NO",
            "  No. ",
            "No!",
            "**No**",
            "'No'",
            "No, there is no dog visible.",
            "No - absent from the scene.",
            "No: I only see a car.",
            "No\nNothing like that appears.",
            "Answer: No.",
            "answer: no",
        ]
        for text in no_cases:
            with self.subTest(text=text):
                self.assertIs(parse_yes_no(text), False)

    def test_ambiguous_or_invalid_returns_none(self) -> None:
        invalid_cases: list[str | None] = [
            None,
            "",
            "   ",
            "Maybe",
            "I cannot tell from the image.",
            "Yesterday it rained.",
            "Nothing is clear.",
            "None of the above.",
            "Not sure.",
            "No-one knows.",
            "Yes/No",
            "Yes or no",
            "No/Yes",
            "Answer: Yes/No",
            "Yes's",
            "I think yes.",
            "True",
            "False",
            "1",
            "0",
            "Yeah",
            "Nope",
        ]
        for text in invalid_cases:
            with self.subTest(text=text):
                self.assertIsNone(parse_yes_no(text))


class TestMockVLMClient(unittest.TestCase):
    """Verify deterministic MockVLMClient sequence, rule, and protocol behavior."""

    def test_sequence_and_exhaustion(self) -> None:
        client = MockVLMClient(responses=["Yes.", "No!", "Unclear"])
        self.assertIsInstance(client, VLMClient)

        r1 = client.answer_yes_no(b"\x89PNG\r\n\x1a\nabc", "Q1?")
        r2 = client.answer_yes_no(b"\x89PNG\r\n\x1a\nabc", "Q2?")
        r3 = client.answer_yes_no(b"\x89PNG\r\n\x1a\nabc", "Q3?")

        self.assertIs(r1.parsed, True)
        self.assertIs(r2.parsed, False)
        self.assertIsNone(r3.parsed)
        self.assertEqual(r3.text, "Unclear")
        self.assertEqual(client.call_count, 3)

        with self.assertRaises(VLMClientError):
            client.answer_yes_no(b"img", "Q4?")

    def test_responder_rule_and_cycle(self) -> None:
        rule_client = MockVLMClient(
            responder=lambda img, q: "Yes" if "dog" in q.lower() else "No"
        )
        self.assertIs(rule_client.answer_yes_no(b"img", "Is there a dog?").parsed, True)
        self.assertIs(rule_client.answer_yes_no(b"img", "Is there a car?").parsed, False)

        cyclic = MockVLMClient(responses=["Yes", "No"], cycle=True)
        self.assertEqual(
            [cyclic.answer_yes_no(b"x", "Q?").parsed for _ in range(4)],
            [True, False, True, False],
        )


class TestOpenAICompatibleClient(unittest.TestCase):
    """Verify OpenAICompatibleClient HTTP framing, retries, env config, and key hygiene."""

    def test_missing_env_raises_configuration_error(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(check_vlm_env(), [ENV_API_KEY, ENV_BASE_URL, ENV_MODEL])
            with self.assertRaises(VLMConfigurationError) as ctx:
                OpenAICompatibleClient()
            msg = str(ctx.exception)
            self.assertIn(ENV_API_KEY, msg)
            self.assertIn(ENV_BASE_URL, msg)
            self.assertIn(ENV_MODEL, msg)

    def test_env_loading_request_payload_and_key_not_exposed(self) -> None:
        secret_key = "sk-super-secret-do-not-leak-999"
        png_bytes = b"\x89PNG\r\n\x1a\nfake-png-content"
        captured: dict[str, Any] = {}

        def fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            captured["url"] = req.full_url
            captured["timeout"] = timeout
            captured["headers"] = dict(req.header_items())
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeHTTPResponse(
                {
                    "model": "test-vision-model",
                    "choices": [{"message": {"content": "Yes, there is a dog."}}],
                }
            )

        env = {
            ENV_API_KEY: secret_key,
            ENV_BASE_URL: "https://api.example.test/v1/",
            ENV_MODEL: "test-vision-model",
        }
        with patch.dict(os.environ, env, clear=True):
            client = OpenAICompatibleClient(timeout_s=12.5, max_retries=1)
            self.assertNotIn(secret_key, repr(client))
            self.assertEqual(client.decoding_params, {"temperature": 0.0, "max_tokens": 16})

            with patch.object(client._opener, "open", side_effect=fake_urlopen):
                ans = client.answer_yes_no(png_bytes, "Is there a dog?")

        self.assertEqual(captured["url"], "https://api.example.test/v1/chat/completions")
        self.assertEqual(captured["timeout"], 12.5)
        self.assertEqual(captured["headers"].get("Authorization"), f"Bearer {secret_key}")

        expected_b64 = base64.b64encode(png_bytes).decode("ascii")
        user_content = captured["body"]["messages"][1]["content"]
        self.assertEqual(user_content[0], {"type": "text", "text": "Is there a dog?"})
        self.assertEqual(
            user_content[1]["image_url"]["url"],
            f"data:image/png;base64,{expected_b64}",
        )

        self.assertEqual(ans.text, "Yes, there is a dog.")
        self.assertIs(ans.parsed, True)
        self.assertEqual(ans.model_id, "test-vision-model")
        self.assertGreaterEqual(ans.latency_s, 0.0)
        self.assertNotIn(secret_key, repr(ans))

    def test_retries_transient_error_then_succeeds(self) -> None:
        sleeps: list[float] = []
        attempts = {"count": 0}

        def flaky_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise urllib.error.HTTPError(
                    req.full_url,
                    503,
                    "Service Unavailable",
                    hdrs=None,  # type: ignore[arg-type]
                    fp=io.BytesIO(b"temporary outage"),
                )
            return _FakeHTTPResponse(
                {
                    "model": "vlm-x",
                    "choices": [
                        {
                            "message": {
                                "content": [{"type": "text", "text": "No."}]
                            }
                        }
                    ],
                }
            )

        client = OpenAICompatibleClient(
            api_key="sk-test",
            base_url="https://api.example.test/v1",
            model="vlm-x",
            max_retries=2,
            retry_backoff_s=0.1,
            sleep_fn=sleeps.append,
        )
        with patch.object(client._opener, "open", side_effect=flaky_urlopen):
            ans = client.answer_yes_no(b"\xff\xd8\xffjpegdata", "Is there a cat?")

        self.assertEqual(attempts["count"], 2)
        self.assertEqual(sleeps, [0.1])
        self.assertIs(ans.parsed, False)

    def test_non_retryable_error_fails_immediately_and_scrubs_api_key(self) -> None:
        secret = "sk-do-not-expose-me"
        attempts = {"count": 0}

        def failing_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            attempts["count"] += 1
            raise urllib.error.HTTPError(
                req.full_url,
                401,
                "Unauthorized",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(f"Invalid key {secret}".encode("utf-8")),
            )

        client = OpenAICompatibleClient(
            api_key=secret,
            base_url="https://api.example.test/v1",
            model="vlm-x",
            max_retries=3,
            retry_backoff_s=0.0,
        )
        with patch.object(client._opener, "open", side_effect=failing_urlopen):
            with self.assertRaises(VLMRequestError) as ctx:
                client.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Is there a bus?")

        self.assertEqual(attempts["count"], 1)
        self.assertIn("401", str(ctx.exception))
        self.assertNotIn(secret, str(ctx.exception))
        self.assertIn("[REDACTED]", str(ctx.exception))

    def test_timeout_exhausts_retries(self) -> None:
        attempts = {"count": 0}

        def timeout_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            attempts["count"] += 1
            raise TimeoutError("timed out")

        client = OpenAICompatibleClient(
            api_key="sk-test",
            base_url="https://api.example.test/v1",
            model="vlm-x",
            max_retries=2,
            retry_backoff_s=0.0,
        )
        with patch.object(client._opener, "open", side_effect=timeout_urlopen):
            with self.assertRaises(VLMRequestError) as ctx:
                client.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Q?")

        self.assertEqual(attempts["count"], 3)
        self.assertIn("3 attempt(s)", str(ctx.exception))

    def test_prompt_sha256_deterministic_and_distinct(self) -> None:
        h1 = prompt_sha256("Is there a dog?")
        h2 = prompt_sha256("Is there a dog?")
        h3 = prompt_sha256("Is there a cat?")
        h4 = prompt_sha256("Is there a dog?", system_prompt="Different system prompt.")
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)
        self.assertNotEqual(h1, h4)

    def test_budget_enforced_per_http_attempt_including_retries(self) -> None:
        from visprobe.audit.budget import BudgetExceededError, BudgetGuard

        # Budget=1 with max_retries=2: timeout on attempt 1 must NOT execute retry #2.
        attempts = {"count": 0}

        def timeout_then_ok(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            attempts["count"] += 1
            if attempts["count"] <= 2:
                raise TimeoutError("timed out")
            return _FakeHTTPResponse({"choices": [{"message": {"content": "Yes"}}]})

        client = OpenAICompatibleClient(
            api_key="sk-test",
            base_url="https://api.example.test/v1",
            model="vlm-x",
            max_retries=2,
            retry_backoff_s=0.0,
        )
        budget1 = BudgetGuard(limit=1)
        with patch.object(client._opener, "open", side_effect=timeout_then_ok):
            with self.assertRaises(BudgetExceededError):
                client.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Q?", budget=budget1)
        self.assertEqual(attempts["count"], 1)
        self.assertEqual(budget1.used, 1)

        # Budget=3 allows 2 transient failures + 1 success (exact 3 attempts).
        attempts["count"] = 0
        budget3 = BudgetGuard(limit=3)
        with patch.object(client._opener, "open", side_effect=timeout_then_ok):
            ans = client.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Q?", budget=budget3)
        self.assertEqual(attempts["count"], 3)
        self.assertEqual(budget3.used, 3)
        self.assertIs(ans.parsed, True)

    def test_protocol_and_deployment_id_normalization_without_api_key(self) -> None:
        c_a1 = OpenAICompatibleClient(
            api_key="sk-key-one-111111",
            base_url="https://server-a.example.test/v1/",
            model="shared-model",
        )
        c_a2 = OpenAICompatibleClient(
            api_key="sk-key-two-222222",
            base_url="HTTPS://SERVER-A.EXAMPLE.TEST:443/v1/chat/completions",
            model="shared-model",
        )
        c_b = OpenAICompatibleClient(
            api_key="sk-key-one-111111",
            base_url="https://server-b.example.test/v1",
            model="shared-model",
        )

        self.assertIsInstance(c_a1, VLMClient)
        self.assertEqual(c_a1.deployment_id, c_a2.deployment_id)
        self.assertNotEqual(c_a1.deployment_id, c_b.deployment_id)
        self.assertNotIn("sk-key-one-111111", c_a1.deployment_id)
        self.assertNotIn("sk-key-two-222222", c_a2.deployment_id)

        class _IncompleteClient:
            def answer_yes_no(self, image_bytes: bytes, question: str) -> Any:
                raise NotImplementedError

        self.assertNotIsInstance(_IncompleteClient(), VLMClient)

    def test_malformed_response_structures_raise_vlm_request_error(self) -> None:
        client = OpenAICompatibleClient(
            api_key="sk-test",
            base_url="https://api.example.test/v1",
            model="vlm-x",
            max_retries=0,
        )
        malformed_payloads: list[dict[str, Any]] = [
            {"choices": [{"message": {}}]},
            {"choices": [{"message": {"role": "assistant"}}]},
            {"choices": [{"message": {"content": None}}]},
            {"choices": [{"message": {"content": []}}]},
            {"choices": [{"message": {"content": [{"type": "image_url", "url": "x"}]}}]},
            {"choices": [{"message": {"content": [{"type": "text", "text": 123}]}}]},
            {"choices": [{"message": {"content": ["not-a-dict"]}}]},
        ]
        for payload in malformed_payloads:
            with self.subTest(payload=payload):
                with patch.object(
                    client._opener, "open", return_value=_FakeHTTPResponse(payload)
                ):
                    with self.assertRaises(VLMRequestError):
                        client.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Is there a dog?")

        # Well-formed unparseable model prose is NOT a structural error.
        valid_unparseable = {"choices": [{"message": {"content": "I cannot tell."}}]}
        with patch.object(
            client._opener, "open", return_value=_FakeHTTPResponse(valid_unparseable)
        ):
            ans = client.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Is there a dog?")
        self.assertEqual(ans.text, "I cannot tell.")
        self.assertIsNone(ans.parsed)

    def test_http_error_body_scrubbed_before_truncation_across_500_char_boundary(self) -> None:
        secret = "sk-boundary-secret-token-987654321"
        body = ("x" * 492 + secret + " trailing").encode("utf-8")

        def failing_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            raise urllib.error.HTTPError(
                req.full_url,
                500,
                "Internal Server Error",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(body),
            )

        client = OpenAICompatibleClient(
            api_key=secret,
            base_url="https://api.example.test/v1",
            model="vlm-x",
            max_retries=0,
        )
        with patch.object(client._opener, "open", side_effect=failing_urlopen):
            with self.assertRaises(VLMRequestError) as ctx:
                client.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Q?")

        msg = str(ctx.exception)
        self.assertNotIn(secret, msg)
        self.assertNotIn("sk-boundary", msg)
        self.assertNotIn("sk-bound", msg)

    def test_successful_response_echoing_api_key_is_redacted(self) -> None:
        secret = "sk-echoed-response-secret-4242"
        payload = {
            "model": f"proxy-{secret}",
            "choices": [{"message": {"content": f"Yes (debug echo: {secret})"}}],
        }
        client = OpenAICompatibleClient(
            api_key=secret,
            base_url="https://api.example.test/v1",
            model="vlm-x",
            max_retries=0,
        )
        with patch.object(client._opener, "open", return_value=_FakeHTTPResponse(payload)):
            ans = client.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Is there a dog?")

        self.assertNotIn(secret, ans.text)
        self.assertNotIn(secret, ans.model_id)
        self.assertNotIn(secret, repr(ans))
        self.assertIn("[REDACTED]", ans.text)
        self.assertIs(ans.parsed, True)

    def test_url_credentials_and_query_params_sanitized_in_repr_and_errors(self) -> None:
        secret_key = "sk-bearer-secret-7777"
        raw_url = (
            "https://alice:url-secret-pw@api.example.test/v1"
            "?api_key=query-secret-val#secretfrag"
        )
        # Query-bearing URL without explicit deployment_id must fail cleanly without leaking secrets.
        with self.assertRaises(VLMConfigurationError) as missing_dep_ctx:
            OpenAICompatibleClient(
                api_key=secret_key,
                base_url=raw_url,
                model="vlm-x",
                max_retries=0,
            )
        missing_dep_msg = str(missing_dep_ctx.exception)
        for leaked_token in ("alice", "url-secret-pw", "query-secret-val", "secretfrag", secret_key):
            self.assertNotIn(leaked_token, missing_dep_msg)
        self.assertIn("deployment_id", missing_dep_msg)

        client = OpenAICompatibleClient(
            api_key=secret_key,
            base_url=raw_url,
            model="vlm-x",
            deployment_id="example-gateway",
            max_retries=0,
        )

        for leaked_token in ("alice", "url-secret-pw", "query-secret-val", "secretfrag", secret_key):
            self.assertNotIn(leaked_token, repr(client))
            self.assertNotIn(leaked_token, client.deployment_id)

        def network_fail(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            raise urllib.error.URLError(
                f"connection refused for {req.full_url} with key {secret_key}"
            )

        with patch.object(client._opener, "open", side_effect=network_fail):
            with self.assertRaises(VLMRequestError) as ctx:
                client.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Q?")

        err_msg = str(ctx.exception)
        for leaked_token in ("alice", "url-secret-pw", "query-secret-val", "secretfrag", secret_key):
            self.assertNotIn(leaked_token, err_msg)
        self.assertIn("https://api.example.test/v1/chat/completions", err_msg)

        # Invalid URL scheme must also sanitize credentials/query in VLMConfigurationError.
        with self.assertRaises(VLMConfigurationError) as cfg_ctx:
            OpenAICompatibleClient(
                api_key=secret_key,
                base_url="ftp://alice:url-secret-pw@bad.example.test/v1?token=query-secret-val",
                model="vlm-x",
            )
        cfg_msg = str(cfg_ctx.exception)
        for leaked_token in ("alice", "url-secret-pw", "query-secret-val"):
            self.assertNotIn(leaked_token, cfg_msg)

    def test_query_params_require_explicit_non_secret_deployment_id(self) -> None:
        # R1: Query-routed deployments must not silently collapse onto the same default deployment_id.
        for url_with_query in (
            "https://gateway.example.test/v1?deployment=blue",
            "https://gateway.example.test/v1?deployment=green",
            "https://gateway.example.test/v1?api-version=2024-06-01",
            "https://alice:secretpw@gateway.example.test/v1?api_key=qsec&deployment=blue",
        ):
            with self.subTest(base_url=url_with_query):
                with self.assertRaises(VLMConfigurationError) as ctx:
                    OpenAICompatibleClient(
                        api_key="sk-test-r1",
                        base_url=url_with_query,
                        model="shared-model",
                    )
                msg = str(ctx.exception)
                self.assertIn("deployment_id", msg)
                for forbidden in ("deployment=blue", "deployment=green", "qsec", "secretpw", "alice"):
                    self.assertNotIn(forbidden, msg)

        # Explicit non-secret deployment_id isolates blue vs green while preserving query on HTTP request.
        blue = OpenAICompatibleClient(
            api_key="sk-test-r1",
            base_url="https://gateway.example.test/v1?deployment=blue",
            model="shared-model",
            deployment_id="gw-blue",
            max_retries=0,
        )
        green = OpenAICompatibleClient(
            api_key="sk-test-r1",
            base_url="https://gateway.example.test/v1?deployment=green",
            model="shared-model",
            deployment_id="gw-green",
            max_retries=0,
        )
        self.assertNotEqual(blue.deployment_id, green.deployment_id)
        self.assertNotIn("deployment=blue", blue.deployment_id)
        self.assertNotIn("deployment=green", green.deployment_id)
        self.assertNotIn("deployment=blue", repr(blue))
        self.assertNotIn("deployment=green", repr(green))

        seen_urls: list[str] = []

        def record_url(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            seen_urls.append(req.full_url)
            return _FakeHTTPResponse({"choices": [{"message": {"content": "Yes"}}]})

        with patch.object(blue._opener, "open", side_effect=record_url):
            blue.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Is there a dog?")
        with patch.object(green._opener, "open", side_effect=record_url):
            green.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Is there a dog?")
        self.assertEqual(
            seen_urls,
            [
                "https://gateway.example.test/v1/chat/completions?deployment=blue",
                "https://gateway.example.test/v1/chat/completions?deployment=green",
            ],
        )

        # Reject secrets or raw query strings in explicit deployment_id.
        for bad_dep in (
            "gw?deployment=blue",
            "gw#frag",
            "sk-test-r1",
            "prefix-urlsecretpw-suffix",
        ):
            with self.subTest(bad_deployment_id=bad_dep):
                with self.assertRaises(ValueError):
                    OpenAICompatibleClient(
                        api_key="sk-test-r1",
                        base_url="https://alice:urlsecretpw@gateway.example.test/v1?deployment=blue",
                        model="shared-model",
                        deployment_id=bad_dep,
                    )

        # URLs without query parameters (including bare trailing '?') still derive default deployment_id.
        no_query = OpenAICompatibleClient(
            api_key="sk-test-r1",
            base_url="https://gateway.example.test/v1",
            model="shared-model",
        )
        bare_q = OpenAICompatibleClient(
            api_key="sk-test-r1",
            base_url="https://gateway.example.test/v1?",
            model="shared-model",
        )
        self.assertEqual(no_query.deployment_id, bare_q.deployment_id)

    def test_cross_origin_302_redirect_blocked_without_leaking_authorization(self) -> None:
        import email.message
        import http.client

        secret_key = "sk-redirect-secret-99999"

        cases = [
            ("different_host", "http://server-a.example.test/v1", "http://evil.attacker.test/steal"),
            ("different_port", "http://server-a.example.test:8000/v1", "http://server-a.example.test:8001/steal"),
            ("scheme_downgrade", "https://server-a.example.test/v1", "http://server-a.example.test/steal"),
        ]

        for case_name, base_url, redirect_location in cases:
            with self.subTest(case=case_name):
                seen_hosts: list[tuple[str, int | None, dict[str, str]]] = []

                class _FakeResp:
                    def __init__(self, status: int, location: str | None = None) -> None:
                        self.status = status
                        self.code = status
                        self.reason = "Found" if status == 302 else "OK"
                        self.headers = email.message.Message()
                        if location is not None:
                            self.headers["Location"] = location
                        self.msg = self.headers
                        self._body = io.BytesIO(b"redirecting")

                    def info(self) -> email.message.Message:
                        return self.headers

                    def read(self, amt: int | None = None) -> bytes:
                        return self._body.read(amt)

                    def readline(self, limit: int = -1) -> bytes:
                        return self._body.readline(limit)

                    def close(self) -> None:
                        self._body.close()

                    def getheaders(self) -> list[tuple[str, str]]:
                        return list(self.headers.items())

                _orig_get_content_length = http.client.HTTPConnection._get_content_length

                class _FakeConn:
                    _get_content_length = staticmethod(_orig_get_content_length)

                    def __init__(self, host: str, port: int | None = None, **kwargs: Any) -> None:
                        self.host = host
                        self.port = port
                        self.sock = None
                        self._headers: dict[str, str] = {}

                    def set_debuglevel(self, level: int) -> None:
                        return None

                    def set_tunnel(
                        self,
                        host: str,
                        port: int | None = None,
                        headers: Mapping[str, str] | None = None,
                    ) -> None:
                        return None

                    def request(
                        self,
                        method: str,
                        url: str,
                        body: Any = None,
                        headers: Mapping[str, str] | None = None,
                        **kwargs: Any,
                    ) -> None:
                        hdr_map = dict(headers or {})
                        seen_hosts.append((self.host, self.port, hdr_map))

                    def getresponse(self) -> _FakeResp:
                        return _FakeResp(302, location=redirect_location)

                    def close(self) -> None:
                        return None

                with patch.dict(os.environ, {}, clear=True):
                    client = OpenAICompatibleClient(
                        api_key=secret_key,
                        base_url=base_url,
                        model="vlm-x",
                        max_retries=0,
                    )
                    with (
                        patch.object(http.client, "HTTPConnection", _FakeConn),
                        patch.object(http.client, "HTTPSConnection", _FakeConn),
                    ):
                        with self.assertRaises(VLMRequestError) as ctx:
                            client.answer_yes_no(b"\x89PNG\r\n\x1a\n123", "Is there a dog?")

                self.assertIn("cross-origin", str(ctx.exception).lower())
                self.assertNotIn(secret_key, str(ctx.exception))
                # Only the initial origin was contacted; redirect target NEVER received a request.
                self.assertEqual(len(seen_hosts), 1)
                self.assertEqual(seen_hosts[0][2].get("Authorization"), f"Bearer {secret_key}")
                self.assertNotIn("evil.attacker.test", seen_hosts[0][0])

    def test_wrapped_urlopen_cannot_bypass_redirect_guard_or_budget(self) -> None:
        import email.message
        import http.client

        from visprobe.audit.budget import BudgetExceededError, BudgetGuard

        secret_key = "sk-r2-wrapped-urlopen-secret-999"
        orig_urlopen = urllib.request.urlopen
        wrapper_calls = {"n": 0}

        def transparent_urlopen(*args: Any, **kwargs: Any) -> Any:
            wrapper_calls["n"] += 1
            return orig_urlopen(*args, **kwargs)

        def make_transport(redirect_location: str) -> tuple[type[Any], list[tuple[str, int | None, str, dict[str, str]]]]:
            seen_requests: list[tuple[str, int | None, str, dict[str, str]]] = []
            _orig_get_content_length = http.client.HTTPConnection._get_content_length

            class _FakeResp:
                def __init__(self, status: int, body: bytes, location: str | None = None) -> None:
                    self.status = status
                    self.code = status
                    self.reason = "Found" if status == 302 else "OK"
                    self.headers = email.message.Message()
                    if location is not None:
                        self.headers["Location"] = location
                    self.msg = self.headers
                    self._body = io.BytesIO(body)

                def info(self) -> email.message.Message:
                    return self.headers

                def read(self, amt: int | None = None) -> bytes:
                    return self._body.read(amt)

                def readline(self, limit: int = -1) -> bytes:
                    return self._body.readline(limit)

                def close(self) -> None:
                    self._body.close()

                def getheaders(self) -> list[tuple[str, str]]:
                    return list(self.headers.items())

                def __enter__(self) -> _FakeResp:
                    return self

                def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                    self.close()

            class _FakeConn:
                _get_content_length = staticmethod(_orig_get_content_length)

                def __init__(self, host: str, port: int | None = None, **kwargs: Any) -> None:
                    self.host = host
                    self.port = port
                    self.sock = None
                    self._last_url = ""

                def set_debuglevel(self, level: int) -> None:
                    return None

                def set_tunnel(
                    self,
                    host: str,
                    port: int | None = None,
                    headers: Any = None,
                ) -> None:
                    return None

                def request(
                    self,
                    method: str,
                    url: str,
                    body: Any = None,
                    headers: Any = None,
                    **kwargs: Any,
                ) -> None:
                    self._last_url = url
                    seen_requests.append((self.host, self.port, url, dict(headers or {})))

                def getresponse(self) -> _FakeResp:
                    if len(seen_requests) == 1:
                        return _FakeResp(302, b"redirecting", location=redirect_location)
                    ok_payload = json.dumps(
                        {"model": "vlm-x", "choices": [{"message": {"content": "Yes"}}]}
                    ).encode("utf-8")
                    return _FakeResp(200, ok_payload)

                def close(self) -> None:
                    return None

            return _FakeConn, seen_requests

        # Case 1 (Astra R2 repro): cross-origin 302 with budget=1 while urlopen is wrapped.
        fake_conn_xorigin, seen_xorigin = make_transport("http://evil.attacker.test/steal")
        budget_xorigin = BudgetGuard(limit=1)
        with patch.dict(os.environ, {}, clear=True):
            client_xorigin = OpenAICompatibleClient(
                api_key=secret_key,
                base_url="http://server-a.example.test/v1",
                model="vlm-x",
                max_retries=2,
            )
            with (
                patch("urllib.request.urlopen", side_effect=transparent_urlopen),
                patch.object(http.client, "HTTPConnection", fake_conn_xorigin),
                patch.object(http.client, "HTTPSConnection", fake_conn_xorigin),
            ):
                with self.assertRaises(VLMRequestError) as ctx:
                    client_xorigin.answer_yes_no(
                        b"\x89PNG\r\n\x1a\n123", "Is there a dog?", budget=budget_xorigin
                    )
        self.assertIn("cross-origin", str(ctx.exception).lower())
        self.assertNotIn(secret_key, str(ctx.exception))
        self.assertEqual(len(seen_xorigin), 1)
        self.assertEqual(seen_xorigin[0][0], "server-a.example.test")
        self.assertEqual(seen_xorigin[0][3].get("Authorization"), f"Bearer {secret_key}")
        self.assertNotIn("evil.attacker.test", seen_xorigin[0][0])
        self.assertEqual(budget_xorigin.used, 1)
        self.assertEqual(wrapper_calls["n"], 0)

        # Case 2: same-origin 302 with budget=1 while urlopen is wrapped -> blocked before 2nd hop.
        fake_conn_same1, seen_same1 = make_transport(
            "http://server-a.example.test/v2/chat/completions"
        )
        budget_same1 = BudgetGuard(limit=1)
        with patch.dict(os.environ, {}, clear=True):
            client_same = OpenAICompatibleClient(
                api_key=secret_key,
                base_url="http://server-a.example.test/v1",
                model="vlm-x",
                max_retries=0,
            )
            with (
                patch("urllib.request.urlopen", side_effect=transparent_urlopen),
                patch.object(http.client, "HTTPConnection", fake_conn_same1),
                patch.object(http.client, "HTTPSConnection", fake_conn_same1),
            ):
                with self.assertRaises(BudgetExceededError):
                    client_same.answer_yes_no(
                        b"\x89PNG\r\n\x1a\n123", "Is there a dog?", budget=budget_same1
                    )
        self.assertEqual(len(seen_same1), 1)
        self.assertEqual(budget_same1.used, 1)
        self.assertEqual(wrapper_calls["n"], 0)

        # Case 3: same-origin 302 with budget=2 while urlopen is wrapped -> exact 2 hops charged.
        fake_conn_same2, seen_same2 = make_transport(
            "http://server-a.example.test/v2/chat/completions"
        )
        budget_same2 = BudgetGuard(limit=2)
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("urllib.request.urlopen", side_effect=transparent_urlopen),
            patch.object(http.client, "HTTPConnection", fake_conn_same2),
            patch.object(http.client, "HTTPSConnection", fake_conn_same2),
        ):
            ans = client_same.answer_yes_no(
                b"\x89PNG\r\n\x1a\n123", "Is there a dog?", budget=budget_same2
            )
        self.assertIs(ans.parsed, True)
        self.assertEqual(len(seen_same2), 2)
        self.assertEqual(budget_same2.used, 2)
        self.assertEqual(wrapper_calls["n"], 0)


if __name__ == "__main__":
    unittest.main()
