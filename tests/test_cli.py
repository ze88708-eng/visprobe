"""Unit tests for the VisProbe CLI (visprobe.cli)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import urllib.request
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from visprobe import __version__
from visprobe.cli import load_yaml_config, main
from visprobe.clients.vlm import ENV_API_KEY, ENV_BASE_URL, ENV_MODEL

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLE_CONFIG = REPO_ROOT / "configs" / "example.yaml"
DEMO_JSONL = REPO_ROOT / "examples" / "synthetic_demo.jsonl"


class TestVisProbeCLI(unittest.TestCase):
    """Verify --version, demo, replay, audit env checks, and --json output."""

    def test_version_flag_prints_version_and_exits_zero(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["--version"])
        self.assertEqual(code, 0)
        self.assertEqual(out.getvalue().strip(), f"visprobe {__version__}")

    def test_no_args_prints_help_and_exits_zero(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            code = main([])
        self.assertEqual(code, 0)
        self.assertIn("visprobe", out.getvalue())

    def test_demo_text_and_json_output_mark_synthetic(self) -> None:
        out_text = io.StringIO()
        with redirect_stdout(out_text):
            code = main(["demo", "--tier", "all", "--seed", "42"])
        self.assertEqual(code, 0)
        rendered = out_text.getvalue()
        self.assertIn("SYNTHETIC", rendered)
        self.assertIn("256px", rendered)
        self.assertIn("128px", rendered)
        self.assertIn("96px", rendered)

        out_json = io.StringIO()
        with redirect_stdout(out_json):
            code_j = main(["demo", "--tier", "96px", "--seed", "42", "--json"])
        self.assertEqual(code_j, 0)
        payload = json.loads(out_json.getvalue())
        self.assertEqual(payload["data_source"], "SYNTHETIC")
        self.assertIn("SYNTHETIC", payload["synthetic_notice"])
        self.assertIn("frozen population", payload["replay_scope_note"])
        self.assertEqual(payload["results"]["96px"]["decision"], "FAIL")

    def test_demo_multi_seed_json(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["--json", "demo", "--tier", "256px", "--seed", "0", "--num-seeds", "20"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())
        summary = payload["results"]["256px"]
        self.assertEqual(summary["num_runs"], 20)
        self.assertIn("mean_n", summary)
        self.assertIn("p90_n", summary)

    def test_replay_with_example_config_and_synthetic_file(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(
                [
                    "replay",
                    "--input",
                    str(DEMO_JSONL),
                    "--tier",
                    "96px",
                    "--seed",
                    "42",
                    "--config",
                    str(EXAMPLE_CONFIG),
                    "--json",
                ]
            )
        self.assertEqual(code, 0)
        report = json.loads(out.getvalue())
        self.assertEqual(report["tier"], "96px")
        self.assertEqual(report["decision"], "FAIL")
        self.assertEqual(report["config"]["checkpoints"], [100, 150, 200])

    def test_audit_missing_env_vars_returns_clear_error_without_leaking_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest = Path(tmpdir) / "manifest.jsonl"
            manifest.write_text("", encoding="utf-8")

            # All env vars missing
            err1 = io.StringIO()
            with patch.dict(os.environ, {}, clear=True):
                with redirect_stderr(err1):
                    code1 = main(["audit", "--manifest", str(manifest), "--tier", "128px"])
            self.assertNotEqual(code1, 0)
            msg1 = err1.getvalue()
            self.assertIn(ENV_API_KEY, msg1)
            self.assertIn(ENV_BASE_URL, msg1)
            self.assertIn(ENV_MODEL, msg1)

            # Partial env: API key set, others missing -> error must NOT leak key value.
            secret = "sk-never-print-this-key"
            err2 = io.StringIO()
            with patch.dict(os.environ, {ENV_API_KEY: secret}, clear=True):
                with redirect_stderr(err2):
                    code2 = main(["audit", "--manifest", str(manifest), "--tier", "128px"])
            self.assertNotEqual(code2, 0)
            msg2 = err2.getvalue()
            self.assertIn(ENV_BASE_URL, msg2)
            self.assertIn(ENV_MODEL, msg2)
            self.assertNotIn(secret, msg2)

    def test_example_yaml_loads_and_rejects_embedded_api_key(self) -> None:
        cfg = load_yaml_config(EXAMPLE_CONFIG)
        self.assertEqual(cfg["audit"]["population_size"], 400)
        self.assertEqual(cfg["vision"]["standard_size"], 512)
        self.assertEqual(cfg["budget"]["max_api_calls"], 600)

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_cfg = Path(tmpdir) / "bad.yaml"
            bad_cfg.write_text("client:\n  api_key: sk-forbidden\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_yaml_config(bad_cfg)

    def test_audit_cli_end_to_end_with_mocked_http_and_no_key_leak(self) -> None:
        import numpy as np
        from PIL import Image

        class _StubResp:
            def __init__(self, text: str) -> None:
                self._data = json.dumps(
                    {
                        "model": "mock-remote-vlm",
                        "choices": [{"message": {"content": text}}],
                    }
                ).encode("utf-8")

            def read(self) -> bytes:
                return self._data

            def __enter__(self) -> _StubResp:
                return self

            def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                return None

        secret_key = "sk-cli-audit-secret-value"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest = tmp / "manifest.jsonl"
            cache_db = tmp / "audit_cache.sqlite"
            xs = np.arange(64, dtype=np.int32)[None, :]
            ys = np.arange(48, dtype=np.int32)[:, None]

            rows: list[str] = []
            for i in range(6):
                img_file = tmp / f"img_{i}.png"
                r = ((xs * 19 + ys * 23 + i * 41) % 256).astype(np.uint8)
                g = (((xs ^ ys) * 11 + i * 37) % 256).astype(np.uint8)
                b = ((xs * 5 + ys * 17 + i * 13) % 256).astype(np.uint8)
                Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB").save(
                    img_file, format="PNG"
                )
                rows.append(
                    json.dumps(
                        {
                            "item_id": f"q_{i}",
                            "source_id": f"s_{i}",
                            "image_path": img_file.name,
                            "question": f"Is item {i} present?",
                            "label": True,
                        }
                    )
                )
            manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")

            env = {
                ENV_API_KEY: secret_key,
                ENV_BASE_URL: "https://api.example.test/v1",
                ENV_MODEL: "mock-remote-vlm",
            }
            out = io.StringIO()
            with patch.dict(os.environ, env, clear=True):
                with patch.object(
                    urllib.request.OpenerDirector, "open", return_value=_StubResp("Yes.")
                ):
                    with redirect_stdout(out):
                        code = main(
                            [
                                "audit",
                                "--manifest",
                                str(manifest),
                                "--tier",
                                "32px",
                                "--standard-size",
                                "64",
                                "--checkpoints",
                                "3,6",
                                "--alphas",
                                "0.02,0.03",
                                "--tolerance",
                                "0.20",
                                "--budget",
                                "20",
                                "--cache",
                                str(cache_db),
                                "--json",
                            ]
                        )

            self.assertEqual(code, 0)
            raw_out = out.getvalue()
            self.assertNotIn(secret_key, raw_out)
            report = json.loads(raw_out)
            self.assertEqual(report["mode"], "live_audit")
            self.assertEqual(report["tier"], "32px")
            self.assertEqual(report["budget"]["used"], report["n_evaluated"] * 2)
            self.assertEqual(report["invalid_responses"]["invalid_total"], 0)
            self.assertEqual(report["config"]["population_size"], 6)
            self.assertEqual(report["config"]["checkpoints"], [3, 6])
            self.assertTrue(cache_db.exists())
            self.assertNotIn(secret_key.encode("utf-8"), cache_db.read_bytes())

    def test_audit_cli_boundary_secret_not_leaked_to_stderr(self) -> None:
        import urllib.error

        import numpy as np
        from PIL import Image

        secret_key = "sk-cli-boundary-secret-123456789"
        err_body = ("e" * 493 + secret_key + " tail").encode("utf-8")
        http_calls = {"n": 0}

        def fail_with_boundary_secret(req: object, timeout: float = 0.0) -> object:
            http_calls["n"] += 1
            url = getattr(req, "full_url", "https://api.example.test/v1/chat/completions")
            raise urllib.error.HTTPError(
                url,
                500,
                "Server Error",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(err_body),
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_file = tmp / "img_0.png"
            Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8), mode="RGB").save(
                img_file, format="PNG"
            )
            manifest = tmp / "manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "item_id": "q_0",
                        "source_id": "s_0",
                        "image_path": img_file.name,
                        "question": "Is a dog visible?",
                        "label": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            cfg_file = tmp / "dep_cfg.yaml"
            cfg_file.write_text(
                "client:\n  deployment_id: boundary-gateway\n  max_retries: 0\n",
                encoding="utf-8",
            )
            env = {
                ENV_API_KEY: secret_key,
                ENV_BASE_URL: "https://user:urlpass@api.example.test/v1?api_key=querysecret",
                ENV_MODEL: "mock-vlm",
            }
            # Without explicit deployment_id, query-bearing URL is rejected cleanly without leaking secrets.
            err_no_dep = io.StringIO()
            with patch.dict(os.environ, env, clear=True):
                with patch.object(
                    urllib.request.OpenerDirector,
                    "open",
                    side_effect=fail_with_boundary_secret,
                ):
                    with redirect_stderr(err_no_dep):
                        code_no_dep = main(
                            [
                                "audit",
                                "--manifest",
                                str(manifest),
                                "--tier",
                                "16px",
                                "--standard-size",
                                "32",
                                "--checkpoints",
                                "1",
                                "--alphas",
                                "0.05",
                                "--tolerance",
                                "0.0",
                                "--cache",
                                str(tmp / "c_no_dep.sqlite"),
                            ]
                        )
            self.assertNotEqual(code_no_dep, 0)
            self.assertEqual(http_calls["n"], 0)
            no_dep_text = err_no_dep.getvalue()
            for token in (secret_key, "urlpass", "querysecret"):
                self.assertNotIn(token, no_dep_text)

            # With explicit deployment_id, HTTP request executes and 500 boundary secret is scrubbed.
            err_buf = io.StringIO()
            with patch.dict(os.environ, env, clear=True):
                with patch.object(
                    urllib.request.OpenerDirector,
                    "open",
                    side_effect=fail_with_boundary_secret,
                ):
                    with redirect_stderr(err_buf):
                        code = main(
                            [
                                "audit",
                                "--manifest",
                                str(manifest),
                                "--tier",
                                "16px",
                                "--standard-size",
                                "32",
                                "--config",
                                str(cfg_file),
                                "--checkpoints",
                                "1",
                                "--alphas",
                                "0.05",
                                "--tolerance",
                                "0.0",
                                "--cache",
                                str(tmp / "c.sqlite"),
                            ]
                        )

            self.assertNotEqual(code, 0)
            self.assertEqual(http_calls["n"], 1)
            stderr_text = err_buf.getvalue()
            self.assertNotIn(secret_key, stderr_text)
            self.assertNotIn("sk-cli-b", stderr_text)
            self.assertNotIn("urlpass", stderr_text)
            self.assertNotIn("querysecret", stderr_text)

    def test_replay_rejects_mismatched_configured_population_size_and_allows_auto_infer(
        self,
    ) -> None:
        # Reproduce Astra M5: remove 1 record from 96px (399 records vs config population_size=400).
        raw_lines = DEMO_JSONL.read_text(encoding="utf-8").splitlines()
        trimmed_lines: list[str] = []
        removed_96 = False
        for line in reversed(raw_lines):
            obj = json.loads(line)
            if not removed_96 and obj.get("tier") == "96px":
                removed_96 = True
                continue
            trimmed_lines.append(line)
        trimmed_lines.reverse()
        self.assertTrue(removed_96)

        with tempfile.TemporaryDirectory() as tmpdir:
            truncated = Path(tmpdir) / "truncated_399.jsonl"
            truncated.write_text("\n".join(trimmed_lines) + "\n", encoding="utf-8")

            # Explicit population_size=400 in example.yaml MUST reject 399-item tier.
            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                code = main(
                    [
                        "replay",
                        "--input",
                        str(truncated),
                        "--tier",
                        "96px",
                        "--seed",
                        "0",
                        "--config",
                        str(EXAMPLE_CONFIG),
                        "--json",
                    ]
                )
            self.assertEqual(code, 2)
            self.assertIn("population_size", err_buf.getvalue())
            self.assertIn("400", err_buf.getvalue())
            self.assertIn("399", err_buf.getvalue())

            # Explicit --population-size 400 without config MUST also reject 399 items.
            err_buf2 = io.StringIO()
            with redirect_stderr(err_buf2):
                code2 = main(
                    [
                        "replay",
                        "--input",
                        str(truncated),
                        "--tier",
                        "96px",
                        "--population-size",
                        "400",
                    ]
                )
            self.assertEqual(code2, 2)
            self.assertIn("population_size", err_buf2.getvalue())

            # Without explicit population_size, auto-inference is allowed (N=399).
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                code3 = main(
                    [
                        "replay",
                        "--input",
                        str(truncated),
                        "--tier",
                        "96px",
                        "--seed",
                        "0",
                        "--json",
                    ]
                )
            self.assertEqual(code3, 0)
            rep = json.loads(out_buf.getvalue())
            self.assertEqual(rep["config"]["population_size"], 399)

    def test_audit_rejects_mismatched_population_size_after_deduplication_before_http(
        self,
    ) -> None:
        import numpy as np
        from PIL import Image

        class _StubResp:
            def read(self) -> bytes:
                return json.dumps(
                    {"model": "mock-vlm", "choices": [{"message": {"content": "Yes"}}]}
                ).encode("utf-8")

            def __enter__(self) -> _StubResp:
                return self

            def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            manifest = tmp / "manifest.jsonl"
            rows: list[str] = []
            # 6 raw rows, with 1 duplicate source_id -> 5 rows after deduplication.
            for i in range(6):
                img_file = tmp / f"img_{i}.png"
                Image.fromarray(np.full((32, 32, 3), i * 30, dtype=np.uint8), mode="RGB").save(
                    img_file, format="PNG"
                )
                rows.append(
                    json.dumps(
                        {
                            "item_id": f"item_{i}",
                            "source_id": "dup_src" if i in (0, 1) else f"src_{i}",
                            "image_path": img_file.name,
                            "question": f"Is item {i} visible?",
                            "label": True,
                        }
                    )
                )
            manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")

            cfg_pop_6 = tmp / "cfg_6.yaml"
            cfg_pop_6.write_text(
                "audit:\n"
                "  population_size: 6\n"
                "  tolerance: 0.2\n"
                "  global_alpha: 0.05\n"
                "  checkpoints: [3, 5]\n"
                "  single_tier_alpha_allocations: [0.02, 0.03]\n",
                encoding="utf-8",
            )
            cfg_pop_5 = tmp / "cfg_5.yaml"
            cfg_pop_5.write_text(
                "audit:\n"
                "  population_size: 5\n"
                "  tolerance: 0.2\n"
                "  global_alpha: 0.05\n"
                "  checkpoints: [3, 5]\n"
                "  single_tier_alpha_allocations: [0.02, 0.03]\n",
                encoding="utf-8",
            )

            env = {
                ENV_API_KEY: "sk-test-m5",
                ENV_BASE_URL: "https://api.example.test/v1",
                ENV_MODEL: "mock-vlm",
            }
            http_calls = {"n": 0}

            def counting_urlopen(req: object, timeout: float = 0.0) -> _StubResp:
                http_calls["n"] += 1
                return _StubResp()

            # With --deduplicate-source-id, actual size is 5 != configured 6 -> MUST reject before HTTP!
            err_buf = io.StringIO()
            with patch.dict(os.environ, env, clear=True):
                with patch.object(
                    urllib.request.OpenerDirector, "open", side_effect=counting_urlopen
                ):
                    with redirect_stderr(err_buf):
                        code = main(
                            [
                                "audit",
                                "--manifest",
                                str(manifest),
                                "--tier",
                                "16px",
                                "--standard-size",
                                "32",
                                "--deduplicate-source-id",
                                "--config",
                                str(cfg_pop_6),
                                "--cache",
                                str(tmp / "c1.sqlite"),
                            ]
                        )
            self.assertEqual(code, 2)
            self.assertEqual(http_calls["n"], 0)
            self.assertIn("population_size", err_buf.getvalue())
            self.assertIn("6", err_buf.getvalue())
            self.assertIn("5", err_buf.getvalue())

            # Matching deduplicated size (5 == 5) succeeds and records AuditConfig in live report.
            out_buf = io.StringIO()
            with patch.dict(os.environ, env, clear=True):
                with patch.object(
                    urllib.request.OpenerDirector, "open", side_effect=counting_urlopen
                ):
                    with redirect_stdout(out_buf):
                        code_ok = main(
                            [
                                "audit",
                                "--manifest",
                                str(manifest),
                                "--tier",
                                "16px",
                                "--standard-size",
                                "32",
                                "--deduplicate-source-id",
                                "--config",
                                str(cfg_pop_5),
                                "--cache",
                                str(tmp / "c2.sqlite"),
                                "--json",
                            ]
                        )
            self.assertEqual(code_ok, 0)
            self.assertGreater(http_calls["n"], 0)
            report = json.loads(out_buf.getvalue())
            self.assertEqual(report["config"]["population_size"], 5)
            self.assertEqual(report["config"]["checkpoints"], [3, 5])
            self.assertEqual(report["config"]["k_accept_max"], 1)

    def test_audit_cli_query_routed_deployments_require_deployment_id_and_isolate_cache(
        self,
    ) -> None:
        import numpy as np
        from PIL import Image

        class _StubResp:
            def __init__(self, text: str) -> None:
                self._data = json.dumps(
                    {
                        "model": "shared-vlm",
                        "choices": [{"message": {"content": text}}],
                    }
                ).encode("utf-8")

            def read(self) -> bytes:
                return self._data

            def __enter__(self) -> _StubResp:
                return self

            def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_file = tmp / "img_0.png"
            xs = np.arange(32, dtype=np.int32)[None, :]
            ys = np.arange(32, dtype=np.int32)[:, None]
            rgb = np.stack(
                [
                    ((xs * 7 + ys * 11) % 256).astype(np.uint8),
                    (((xs ^ ys) * 13) % 256).astype(np.uint8),
                    ((xs * 3 + ys * 17) % 256).astype(np.uint8),
                ],
                axis=-1,
            )
            Image.fromarray(rgb, mode="RGB").save(img_file, format="PNG")

            manifest = tmp / "manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "item_id": "q_0",
                        "source_id": "s_0",
                        "image_path": img_file.name,
                        "question": "Is a dog visible?",
                        "label": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            cache_db = tmp / "shared_gateway_cache.sqlite"
            cfg_blue = tmp / "blue.yaml"
            cfg_blue.write_text(
                "client:\n  deployment_id: gw-blue\n  max_retries: 0\n",
                encoding="utf-8",
            )
            cfg_green = tmp / "green.yaml"
            cfg_green.write_text(
                "client:\n  deployment_id: gw-green\n  max_retries: 0\n",
                encoding="utf-8",
            )

            seen_urls: list[str] = []
            green_calls = {"n": 0}

            def gateway_open(req: object, timeout: float = 0.0) -> _StubResp:
                url = getattr(req, "full_url", "")
                seen_urls.append(url)
                if "deployment=blue" in url:
                    return _StubResp("Yes")
                if "deployment=green" in url:
                    green_calls["n"] += 1
                    # Arm A (1st call) -> Yes, Arm B (2nd call) -> No (regression -> FAIL).
                    return _StubResp("Yes" if green_calls["n"] % 2 == 1 else "No")
                raise AssertionError(f"Unexpected URL: {url}")

            base_args = [
                "audit",
                "--manifest",
                str(manifest),
                "--tier",
                "16px",
                "--standard-size",
                "32",
                "--checkpoints",
                "1",
                "--alphas",
                "0.05",
                "--tolerance",
                "0.0",
                "--budget",
                "10",
                "--cache",
                str(cache_db),
                "--json",
            ]

            env_blue = {
                ENV_API_KEY: "sk-r1-cli",
                ENV_BASE_URL: "https://gateway.example.test/v1?deployment=blue",
                ENV_MODEL: "shared-vlm",
            }
            env_green = {
                ENV_API_KEY: "sk-r1-cli",
                ENV_BASE_URL: "https://gateway.example.test/v1?deployment=green",
                ENV_MODEL: "shared-vlm",
            }

            # 1) blue without client.deployment_id -> rejected with 0 HTTP calls.
            err_blue = io.StringIO()
            with patch.dict(os.environ, env_blue, clear=True):
                with patch.object(
                    urllib.request.OpenerDirector, "open", side_effect=gateway_open
                ):
                    with redirect_stderr(err_blue):
                        code_blue_no_dep = main(base_args)
            self.assertNotEqual(code_blue_no_dep, 0)
            self.assertEqual(seen_urls, [])
            self.assertIn("deployment_id", err_blue.getvalue())
            self.assertNotIn("deployment=blue", err_blue.getvalue())

            # 2) blue with explicit client.deployment_id=gw-blue -> 2 HTTP calls, PASS.
            out_blue = io.StringIO()
            with patch.dict(os.environ, env_blue, clear=True):
                with patch.object(
                    urllib.request.OpenerDirector, "open", side_effect=gateway_open
                ):
                    with redirect_stdout(out_blue):
                        code_blue = main([*base_args, "--config", str(cfg_blue)])
            self.assertEqual(code_blue, 0)
            rep_blue = json.loads(out_blue.getvalue())
            self.assertEqual(rep_blue["decision"], "PASS")
            self.assertEqual(rep_blue["deployment_id"], "gw-blue")
            self.assertEqual(rep_blue["query_accounting"]["http_attempts"], 2)
            self.assertEqual(rep_blue["query_accounting"]["cache_hits"], 0)
            self.assertEqual(len(seen_urls), 2)
            self.assertTrue(all("deployment=blue" in u for u in seen_urls))

            # 3) green without client.deployment_id sharing cache -> rejected with 0 HTTP calls.
            err_green = io.StringIO()
            with patch.dict(os.environ, env_green, clear=True):
                with patch.object(
                    urllib.request.OpenerDirector, "open", side_effect=gateway_open
                ):
                    with redirect_stderr(err_green):
                        code_green_no_dep = main(base_args)
            self.assertNotEqual(code_green_no_dep, 0)
            self.assertEqual(len(seen_urls), 2)
            self.assertIn("deployment_id", err_green.getvalue())
            self.assertNotIn("deployment=green", err_green.getvalue())

            # 4) green with explicit client.deployment_id=gw-green sharing blue's cache -> 0 cache hits, 2 HTTP calls, FAIL.
            out_green = io.StringIO()
            with patch.dict(os.environ, env_green, clear=True):
                with patch.object(
                    urllib.request.OpenerDirector, "open", side_effect=gateway_open
                ):
                    with redirect_stdout(out_green):
                        code_green = main([*base_args, "--config", str(cfg_green)])
            self.assertEqual(code_green, 0)
            rep_green = json.loads(out_green.getvalue())
            self.assertEqual(rep_green["decision"], "FAIL")
            self.assertEqual(rep_green["deployment_id"], "gw-green")
            self.assertEqual(rep_green["query_accounting"]["http_attempts"], 2)
            self.assertEqual(rep_green["query_accounting"]["cache_hits"], 0)
            self.assertEqual(len(seen_urls), 4)
            self.assertTrue(all("deployment=green" in u for u in seen_urls[2:]))

            # 5) Query strings must never be written to the SQLite cache file.
            cache_bytes = cache_db.read_bytes()
            self.assertNotIn(b"deployment=blue", cache_bytes)
            self.assertNotIn(b"deployment=green", cache_bytes)


if __name__ == "__main__":
    unittest.main()
