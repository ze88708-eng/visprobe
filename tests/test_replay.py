"""Unit tests for visprobe.audit.replay and visprobe.audit.live."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from visprobe.audit.budget import BudgetGuard
from visprobe.audit.live import _resolve_image_path, run_live_audit
from visprobe.audit.replay import (
    REPLAY_SCOPE_NOTE,
    FrozenRecord,
    compute_paired_metrics,
    load_frozen,
    multi_seed_replay,
    replay_audit,
)
from visprobe.clients.cache import SQLiteCache
from visprobe.clients.vlm import MockVLMClient
from visprobe.datasets.pope import EvalItem
from visprobe.stats.operating import compute_operating_point
from visprobe.stats.sequential import AuditConfig, Decision


def _build_records(
    tier: str,
    *,
    n_both_correct: int,
    n_regression: int,
    n_recovery: int,
    n_both_wrong: int,
) -> list[FrozenRecord]:
    """Build deterministic FrozenRecord fixtures with exact transition cell counts."""
    records: list[FrozenRecord] = []
    idx = 0
    for _ in range(n_both_correct):
        records.append(FrozenRecord(f"item_{idx:04d}", tier, True, True))
        idx += 1
    for _ in range(n_regression):
        records.append(FrozenRecord(f"item_{idx:04d}", tier, True, False))
        idx += 1
    for _ in range(n_recovery):
        records.append(FrozenRecord(f"item_{idx:04d}", tier, False, True))
        idx += 1
    for _ in range(n_both_wrong):
        records.append(FrozenRecord(f"item_{idx:04d}", tier, False, False))
        idx += 1
    return records


class TestLoadFrozen(unittest.TestCase):
    """Verify JSONL and CSV loading and validation for frozen result tables."""

    def test_load_frozen_jsonl_and_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            jsonl_path = Path(tmpdir) / "frozen.jsonl"
            jsonl_path.write_text(
                "\n".join(
                    [
                        json.dumps({"item_id": "1", "tier": "128px", "a_correct": True, "b_correct": True}),
                        json.dumps({"item_id": "2", "tier": "128px", "a_correct": True, "b_correct": False}),
                        json.dumps({"item_id": "1", "tier": "96px", "a_correct": True, "b_correct": False}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            recs_j = load_frozen(jsonl_path)
            self.assertEqual(len(recs_j), 3)
            self.assertTrue(recs_j[1].is_regression)
            self.assertFalse(recs_j[1].is_recovery)

            csv_path = Path(tmpdir) / "frozen.csv"
            csv_path.write_text(
                "item_id,tier,a_correct,b_correct\n"
                "1,128px,true,true\n"
                "2,128px,1,0\n"
                "3,128px,FALSE,TRUE\n",
                encoding="utf-8",
            )
            recs_c = load_frozen(csv_path)
            self.assertEqual(len(recs_c), 3)
            self.assertTrue(recs_c[1].is_regression)
            self.assertTrue(recs_c[2].is_recovery)

    def test_load_frozen_rejects_bad_rows_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Duplicate (item_id, tier)
            dup_path = Path(tmpdir) / "dup.jsonl"
            dup_path.write_text(
                "\n".join(
                    [
                        json.dumps({"item_id": "1", "tier": "128px", "a_correct": True, "b_correct": True}),
                        json.dumps({"item_id": "1", "tier": "128px", "a_correct": True, "b_correct": False}),
                    ]
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_frozen(dup_path)

            # Non-bool JSON field
            bad_bool = Path(tmpdir) / "bad_bool.jsonl"
            bad_bool.write_text(
                json.dumps({"item_id": "1", "tier": "128px", "a_correct": 1, "b_correct": False}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_frozen(bad_bool)

            # Invalid CSV boolean string
            bad_csv = Path(tmpdir) / "bad.csv"
            bad_csv.write_text(
                "item_id,tier,a_correct,b_correct\n1,128px,maybe,false\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_frozen(bad_csv)


class TestReplayAuditAndMultiSeed(unittest.TestCase):
    """Verify replay decisions, transition matrix identities, and DP cross-check."""

    def setUp(self) -> None:
        self.config = AuditConfig(
            population_size=400,
            checkpoints=[100, 150, 200],
            alpha_allocations=[0.010, 0.015, 0.025],
            tolerance=0.05,
        )

    def test_zero_regression_passes_at_first_checkpoint_and_transition_identities_hold(self) -> None:
        records = _build_records(
            "256px",
            n_both_correct=340,
            n_regression=0,
            n_recovery=10,
            n_both_wrong=50,
        )
        rep1 = replay_audit(records, tier="256px", config=self.config, seed=7)
        rep2 = replay_audit(records, tier="256px", config=self.config, seed=7)

        # Deterministic replay given same seed.
        self.assertEqual(rep1, rep2)
        self.assertEqual(rep1["decision"], str(Decision.PASS))
        self.assertEqual(rep1["n_stopped"], 100)
        self.assertEqual(rep1["k_stopped"], 0)
        self.assertEqual(len(rep1["checkpoints_trajectory"]), 1)
        self.assertFalse(rep1["is_decision_error"])

        # Accounting identity: Acc(A) - Acc(B) == R_harm - R_recovery.
        tm = rep1["transition_matrix"]
        self.assertEqual(
            tm["a1_b1_both_correct"]
            + tm["a1_b0_regression"]
            + tm["a0_b1_recovery"]
            + tm["a0_b0_both_wrong"],
            rep1["n_stopped"],
        )
        self.assertAlmostEqual(
            rep1["accuracy_a"] - rep1["accuracy_b"],
            rep1["regression_rate"] - rep1["recovery_rate"],
            places=12,
        )

        # Call estimates and scope disclaimer.
        self.assertEqual(rep1["call_estimate"]["calls_without_baseline_cache"], 200)
        self.assertEqual(rep1["call_estimate"]["calls_with_baseline_cache"], 100)
        self.assertEqual(rep1["call_estimate"]["full_census_calls"], 800)
        self.assertEqual(rep1["call_estimate"]["calls_saved_vs_full_census"], 600)
        self.assertEqual(rep1["replay_scope_note"], REPLAY_SCOPE_NOTE)

    def test_severe_regression_fails_early_even_when_accuracy_is_masked_by_recovery(self) -> None:
        # 80 regressions (20%) AND 80 recoveries (20%) -> Acc(A) == Acc(B) == 0.50,
        # yet regression rate is 20% >> 5%, so replay MUST detect FAIL!
        records = _build_records(
            "96px",
            n_both_correct=120,
            n_regression=80,
            n_recovery=80,
            n_both_wrong=120,
        )
        metrics = compute_paired_metrics(records)
        self.assertAlmostEqual(metrics["accuracy_a"], 0.50, places=12)
        self.assertAlmostEqual(metrics["accuracy_b"], 0.50, places=12)
        self.assertAlmostEqual(metrics["regression_rate"], 0.20, places=12)
        self.assertAlmostEqual(metrics["recovery_rate"], 0.20, places=12)

        rep = replay_audit(records, tier="96px", config=self.config, seed=123)
        self.assertEqual(rep["decision"], str(Decision.FAIL))
        self.assertEqual(rep["n_stopped"], 100)
        self.assertFalse(rep["is_decision_error"])

    def test_multi_seed_replay_matches_exact_dp_operating_point(self) -> None:
        # Cross-check multi_seed_replay empirical distribution against Step 1 exact DP.
        records = _build_records(
            "128px",
            n_both_correct=320,
            n_regression=12,  # K = 12 (3.0%)
            n_recovery=8,
            n_both_wrong=60,
        )
        summary = multi_seed_replay(
            records,
            tier="128px",
            config=self.config,
            seeds=600,
            base_seed=100,
        )
        exact = compute_operating_point(self.config, K=12)

        rates = summary["decision_rates"]
        self.assertAlmostEqual(
            rates["PASS"] + rates["FAIL"] + rates["INCONCLUSIVE"], 1.0, places=12
        )
        self.assertLess(abs(rates["PASS"] - exact.probability_pass), 0.06)
        self.assertLess(abs(rates["FAIL"] - exact.probability_fail), 0.02)
        self.assertLess(abs(rates["INCONCLUSIVE"] - exact.probability_inconclusive), 0.06)
        self.assertLess(abs(summary["mean_n"] - exact.expected_n), 8.0)
        self.assertGreaterEqual(summary["p90_n"], summary["mean_n"] - 1e-9)
        self.assertLessEqual(summary["p90_n"], 200.0)
        self.assertEqual(summary["replay_scope_note"], REPLAY_SCOPE_NOTE)


class TestLiveAuditRunner(unittest.TestCase):
    """End-to-end offline tests of run_live_audit with MockVLMClient, SQLiteCache, and BudgetGuard."""

    def _create_tiny_dataset(self, tmpdir: str, count: int = 10) -> list[EvalItem]:
        import numpy as np

        items: list[EvalItem] = []
        xs = np.arange(64, dtype=np.int32)[None, :]
        ys = np.arange(48, dtype=np.int32)[:, None]
        for i in range(count):
            img_path = Path(tmpdir) / f"img_{i}.png"
            # High-frequency textured image so standard (64px) and degraded (32px->64px)
            # produce distinct pixel representations and SHA-256 digests.
            r = (((xs * 17 + ys * 31 + i * 29) % 256)).astype(np.uint8)
            g = ((((xs ^ ys) * 13 + i * 53) % 256)).astype(np.uint8)
            b = (((xs * 7 - ys * 19 + i * 11) % 256)).astype(np.uint8)
            arr = np.stack([r, g, b], axis=-1)
            Image.fromarray(arr, mode="RGB").save(img_path, format="PNG")
            items.append(
                EvalItem(
                    item_id=f"item_{i}",
                    source_id=f"src_{i}",
                    image_path=str(img_path),
                    question=f"Is object {i} visible?",
                    label=(i % 2 == 0),
                )
            )
        return items

    def test_live_audit_cache_reuse_and_invalid_parse_tracking(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            items = self._create_tiny_dataset(tmpdir, count=10)
            cfg = AuditConfig(
                population_size=10,
                checkpoints=[4, 8],
                alpha_allocations=[0.02, 0.03],
                tolerance=0.20,
            )
            cache_file = Path(tmpdir) / "cache.sqlite"

            # Return an unparseable response on the first degraded call, valid otherwise.
            call_counter = {"n": 0}

            def responder(img_bytes: bytes, question: str) -> str:
                call_counter["n"] += 1
                if call_counter["n"] == 2:
                    return "Unsure / cannot decide"
                return "Yes"

            client1 = MockVLMClient(responder=responder, model_id="mock-v1")
            budget1 = BudgetGuard(limit=50)
            with SQLiteCache(cache_file) as cache:
                rep1 = run_live_audit(
                    items,
                    tier="32px",
                    config=cfg,
                    client=client1,
                    cache=cache,
                    budget=budget1,
                    seed=0,
                    standard_size=64,
                )

            self.assertFalse(rep1["budget_exhausted"])
            self.assertEqual(rep1["invalid_responses"]["invalid_b"], 1)
            self.assertEqual(rep1["invalid_responses"]["invalid_total"], 1)
            self.assertEqual(budget1.used, client1.call_count)
            self.assertEqual(budget1.cache_hits, 0)

            # Second run against the SAME cache must use 0 budget and 0 live calls!
            client2 = MockVLMClient(default_response="No", model_id="mock-v1")
            budget2 = BudgetGuard(limit=0)
            with SQLiteCache(cache_file) as cache:
                rep2 = run_live_audit(
                    items,
                    tier="32px",
                    config=cfg,
                    client=client2,
                    cache=cache,
                    budget=budget2,
                    seed=0,
                    standard_size=64,
                )

            self.assertEqual(client2.call_count, 0)
            self.assertEqual(budget2.used, 0)
            self.assertEqual(budget2.cache_hits, budget1.used)
            self.assertEqual(rep2["decision"], rep1["decision"])
            self.assertEqual(rep2["transition_matrix"], rep1["transition_matrix"])

    def test_live_audit_halts_cleanly_when_budget_exhausted(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            items = self._create_tiny_dataset(tmpdir, count=10)
            cfg = AuditConfig(
                population_size=10,
                checkpoints=[5, 10],
                alpha_allocations=[0.02, 0.03],
                tolerance=0.20,
            )
            client = MockVLMClient(default_response="Yes", model_id="mock-v1")
            # Budget allows only 3 uncached calls -> 1 complete pair (2 calls) + 1 half pair.
            budget = BudgetGuard(limit=3)
            with SQLiteCache(":memory:") as cache:
                rep = run_live_audit(
                    items,
                    tier="32px",
                    config=cfg,
                    client=client,
                    cache=cache,
                    budget=budget,
                    seed=0,
                    standard_size=64,
                )

            self.assertTrue(rep["budget_exhausted"])
            self.assertEqual(rep["stopped_reason"], "budget_exhausted")
            self.assertEqual(rep["decision"], str(Decision.INCONCLUSIVE))
            self.assertEqual(budget.used, 3)
            self.assertEqual(client.call_count, 3)
            self.assertEqual(rep["n_evaluated"], 1)

    def test_live_audit_retries_respect_hard_budget_and_separate_accounting(self) -> None:
        from typing import Any
        from unittest.mock import patch

        from visprobe.clients.vlm import OpenAICompatibleClient

        class _FakeResp:
            def __init__(self, text: str) -> None:
                self._data = json.dumps(
                    {"model": "vlm-retry", "choices": [{"message": {"content": text}}]}
                ).encode("utf-8")

            def read(self) -> bytes:
                return self._data

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmpdir:
            items = self._create_tiny_dataset(tmpdir, count=6)
            cfg = AuditConfig(
                population_size=6,
                checkpoints=[3, 6],
                alpha_allocations=[0.02, 0.03],
                tolerance=0.20,
            )

            # Case 1 (Astra M1 repro): budget=1, responses=[timeout, timeout, success] -> 1 attempt only.
            attempts_1 = {"n": 0}

            def flaky_1(req: Any, timeout: float = 0.0) -> _FakeResp:
                attempts_1["n"] += 1
                if attempts_1["n"] <= 2:
                    raise TimeoutError("timed out")
                return _FakeResp("Yes")

            client1 = OpenAICompatibleClient(
                api_key="sk-test-m1",
                base_url="https://api.example.test/v1",
                model="vlm-retry",
                max_retries=2,
                retry_backoff_s=0.0,
            )
            budget1 = BudgetGuard(limit=1)
            with SQLiteCache(":memory:") as cache, patch.object(
                client1._opener, "open", side_effect=flaky_1
            ):
                rep1 = run_live_audit(
                    items,
                    tier="32px",
                    config=cfg,
                    client=client1,
                    cache=cache,
                    budget=budget1,
                    seed=0,
                    standard_size=64,
                )

            self.assertEqual(attempts_1["n"], 1)
            self.assertEqual(budget1.used, 1)
            self.assertEqual(rep1["decision"], str(Decision.INCONCLUSIVE))
            self.assertTrue(rep1["budget_exhausted"])
            self.assertEqual(rep1["stopped_reason"], "budget_exhausted")
            self.assertEqual(rep1["query_accounting"]["http_attempts"], 1)
            self.assertEqual(rep1["query_accounting"]["logical_queries"], 1)
            self.assertEqual(rep1["query_accounting"]["completed_logical_queries"], 0)
            self.assertEqual(rep1["query_accounting"]["aborted_logical_queries"], 1)
            self.assertEqual(rep1["query_accounting"]["cache_hits"], 0)

            # Case 2 (Astra M1 repro): budget=2, responses=[timeout, timeout, success, success] -> 2 attempts only.
            attempts_2 = {"n": 0}

            def flaky_2(req: Any, timeout: float = 0.0) -> _FakeResp:
                attempts_2["n"] += 1
                if attempts_2["n"] <= 2:
                    raise TimeoutError("timed out")
                return _FakeResp("Yes")

            budget2 = BudgetGuard(limit=2)
            with SQLiteCache(":memory:") as cache, patch.object(
                client1._opener, "open", side_effect=flaky_2
            ):
                rep2 = run_live_audit(
                    items,
                    tier="32px",
                    config=cfg,
                    client=client1,
                    cache=cache,
                    budget=budget2,
                    seed=0,
                    standard_size=64,
                )

            self.assertEqual(attempts_2["n"], 2)
            self.assertEqual(budget2.used, 2)
            self.assertEqual(rep2["decision"], str(Decision.INCONCLUSIVE))
            self.assertTrue(rep2["budget_exhausted"])
            self.assertEqual(rep2["query_accounting"]["http_attempts"], 2)

            # Case 3: budget=4 completes 1 pair (A takes 3 attempts, B takes 1), then warm cache uses 0 attempts.
            attempts_3 = {"n": 0}

            def flaky_3(req: Any, timeout: float = 0.0) -> _FakeResp:
                attempts_3["n"] += 1
                if attempts_3["n"] <= 2:
                    raise TimeoutError("timed out")
                return _FakeResp("Yes")

            cache_path = Path(tmpdir) / "retry_cache.sqlite"
            budget3 = BudgetGuard(limit=4)
            with SQLiteCache(cache_path) as cache, patch.object(
                client1._opener, "open", side_effect=flaky_3
            ):
                rep3 = run_live_audit(
                    items,
                    tier="32px",
                    config=cfg,
                    client=client1,
                    cache=cache,
                    budget=budget3,
                    seed=0,
                    standard_size=64,
                )
            self.assertEqual(attempts_3["n"], 4)
            self.assertEqual(rep3["n_evaluated"], 1)
            self.assertEqual(rep3["query_accounting"]["logical_queries"], 2)
            self.assertEqual(rep3["query_accounting"]["completed_logical_queries"], 2)
            self.assertEqual(rep3["query_accounting"]["http_attempts"], 4)
            self.assertEqual(rep3["query_accounting"]["cache_hits"], 0)

            # Warm rerun with limit=0 gets 2 free cache hits before stopping on item 2.
            budget4 = BudgetGuard(limit=0)
            with SQLiteCache(cache_path) as cache, patch.object(
                client1._opener, "open", side_effect=AssertionError("no HTTP")
            ):
                rep4 = run_live_audit(
                    items,
                    tier="32px",
                    config=cfg,
                    client=client1,
                    cache=cache,
                    budget=budget4,
                    seed=0,
                    standard_size=64,
                )
            self.assertEqual(rep4["n_evaluated"], 1)
            self.assertEqual(rep4["query_accounting"]["logical_queries"], 2)
            self.assertEqual(rep4["query_accounting"]["http_attempts"], 0)
            self.assertEqual(rep4["query_accounting"]["cache_hits"], 2)
            self.assertEqual(budget4.used, 0)
            self.assertEqual(budget4.cache_hits, 2)

    def test_live_audit_isolates_cache_across_backends_and_rejects_incomplete_client(self) -> None:
        from typing import Any
        from unittest.mock import patch

        from visprobe.clients.vlm import OpenAICompatibleClient, RawAnswer

        class _FakeResp:
            def __init__(self, text: str) -> None:
                self._data = json.dumps(
                    {"model": "shared-vlm", "choices": [{"message": {"content": text}}]}
                ).encode("utf-8")

            def read(self) -> bytes:
                return self._data

            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmpdir:
            items = self._create_tiny_dataset(tmpdir, count=10)
            # Make all labels True so Yes/Yes is A=1,B=1 (PASS) and Yes/No is A=1,B=0 (FAIL).
            all_true_items = [
                EvalItem(
                    item_id=it.item_id,
                    source_id=it.source_id,
                    image_path=it.image_path,
                    question=it.question,
                    label=True,
                )
                for it in items
            ]
            cfg = AuditConfig(
                population_size=10,
                checkpoints=[8, 10],
                alpha_allocations=[0.02, 0.03],
                tolerance=0.20,
            )
            cache_file = Path(tmpdir) / "shared_cache.sqlite"

            # Server A: always answers "Yes" -> zero regressions -> PASS.
            client_a = OpenAICompatibleClient(
                api_key="sk-a",
                base_url="https://server-a.example.test/v1",
                model="shared-vlm",
                max_retries=0,
            )
            calls_a = {"n": 0}

            def responder_a(req: Any, timeout: float = 0.0) -> _FakeResp:
                calls_a["n"] += 1
                return _FakeResp("Yes")

            with SQLiteCache(cache_file) as cache, patch.object(
                client_a._opener, "open", side_effect=responder_a
            ):
                rep_a = run_live_audit(
                    all_true_items,
                    tier="32px",
                    config=cfg,
                    client=client_a,
                    cache=cache,
                    budget=BudgetGuard(limit=50),
                    seed=0,
                    standard_size=64,
                )
            self.assertEqual(rep_a["decision"], str(Decision.PASS))
            self.assertEqual(calls_a["n"], 16)

            # Server B: SAME model_id, SAME cache file, DIFFERENT base_url.
            # Answers "Yes" on standard A (odd calls) and "No" on degraded B (even calls) -> FAIL!
            client_b = OpenAICompatibleClient(
                api_key="sk-b",
                base_url="https://server-b.example.test/v1",
                model="shared-vlm",
                max_retries=0,
            )
            calls_b = {"n": 0}

            def responder_b(req: Any, timeout: float = 0.0) -> _FakeResp:
                calls_b["n"] += 1
                return _FakeResp("Yes" if calls_b["n"] % 2 == 1 else "No")

            with SQLiteCache(cache_file) as cache, patch.object(
                client_b._opener, "open", side_effect=responder_b
            ):
                rep_b = run_live_audit(
                    all_true_items,
                    tier="32px",
                    config=cfg,
                    client=client_b,
                    cache=cache,
                    budget=BudgetGuard(limit=50),
                    seed=0,
                    standard_size=64,
                )
            self.assertEqual(rep_b["decision"], str(Decision.FAIL))
            self.assertEqual(rep_b["query_accounting"]["cache_hits"], 0)
            self.assertEqual(calls_b["n"], 16)
            self.assertNotEqual(rep_a["deployment_id"], rep_b["deployment_id"])

            # Incomplete third-party client must be rejected (no silent 'unknown-model' fallback).
            class _MinimalClient:
                def answer_yes_no(self, image_bytes: bytes, question: str) -> RawAnswer:
                    return RawAnswer(text="Yes", parsed=True, latency_s=0.0, model_id="m")

            with SQLiteCache(":memory:") as cache:
                with self.assertRaises(TypeError):
                    run_live_audit(
                        all_true_items,
                        tier="32px",
                        config=cfg,
                        client=_MinimalClient(),  # type: ignore[arg-type]
                        cache=cache,
                        budget=BudgetGuard(limit=50),
                        seed=0,
                        standard_size=64,
                    )

    def test_live_audit_blocks_pass_when_all_invalid_and_rejects_malformed_without_caching(self) -> None:
        from typing import Any
        from unittest.mock import patch

        from visprobe.clients.vlm import OpenAICompatibleClient, VLMRequestError

        with tempfile.TemporaryDirectory() as tmpdir:
            items = self._create_tiny_dataset(tmpdir, count=10)
            # N=10, tolerance=0.20 (K_accept_max=2), n=8 with k=0 gives p_pass=0.0 <= 0.01 -> statistical PASS.
            cfg = AuditConfig(
                population_size=10,
                checkpoints=[8, 10],
                alpha_allocations=[0.02, 0.03],
                tolerance=0.20,
            )

            # Part 1: All responses are unparseable ("I cannot tell.") -> MUST NOT PASS!
            invalid_client = MockVLMClient(default_response="I cannot tell.", model_id="mock-invalid")
            with SQLiteCache(":memory:") as cache:
                rep = run_live_audit(
                    items,
                    tier="32px",
                    config=cfg,
                    client=invalid_client,
                    cache=cache,
                    budget=BudgetGuard(limit=50),
                    seed=0,
                    standard_size=64,
                )

            self.assertEqual(rep["decision"], str(Decision.INCONCLUSIVE))
            self.assertEqual(rep["statistical_decision"], str(Decision.PASS))
            self.assertEqual(rep["stopped_reason"], "data_quality_gate_failed")
            self.assertEqual(rep["k_observed"], 0)
            self.assertEqual(rep["invalid_responses"]["invalid_a"], 8)
            self.assertEqual(rep["invalid_responses"]["invalid_b"], 8)
            self.assertEqual(rep["invalid_responses"]["invalid_total"], 16)
            self.assertEqual(rep["invalid_responses"]["valid_parse_rate"], 0.0)
            self.assertEqual(rep["invalid_responses"]["scoring_policy"], "invalid_as_incorrect")
            self.assertTrue(rep["invalid_responses"]["scoring_policy_note"])
            self.assertFalse(rep["data_quality_gate"]["passed"])
            self.assertTrue(rep["data_quality_gate"]["blocked_pass"])
            self.assertTrue(rep["data_quality_gate"]["reason"])
            # M5: live report includes actual AuditConfig.
            self.assertEqual(rep["config"]["population_size"], 10)
            self.assertEqual(rep["config"]["checkpoints"], [8, 10])
            self.assertEqual(rep["config"]["k_accept_max"], 2)

            # Part 2: Structurally corrupted JSON missing 'content' raises VLMRequestError & never caches.
            class _MalformedResp:
                def read(self) -> bytes:
                    return json.dumps({"choices": [{"message": {}}]}).encode("utf-8")

                def __enter__(self) -> _MalformedResp:
                    return self

                def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                    return None

            http_client = OpenAICompatibleClient(
                api_key="sk-test-m3",
                base_url="https://api.example.test/v1",
                model="vlm-broken",
                max_retries=0,
            )
            with SQLiteCache(":memory:") as cache:
                with patch.object(
                    http_client._opener, "open", return_value=_MalformedResp()
                ):
                    with self.assertRaises(VLMRequestError):
                        run_live_audit(
                            items,
                            tier="32px",
                            config=cfg,
                            client=http_client,
                            cache=cache,
                            budget=BudgetGuard(limit=50),
                            seed=0,
                            standard_size=64,
                        )
                self.assertEqual(cache.count(), 0)

    def test_live_audit_prevents_secret_echo_from_entering_sqlite_cache(self) -> None:
        import os
        from unittest.mock import patch

        from visprobe.clients.vlm import ENV_API_KEY, OpenAICompatibleClient

        secret = "sk-echo-cache-guard-55555"

        class _EchoResp:
            def read(self) -> bytes:
                return json.dumps(
                    {
                        "model": "vlm-echo",
                        "choices": [{"message": {"content": f"Yes echoed {secret}"}}],
                    }
                ).encode("utf-8")

            def __enter__(self) -> _EchoResp:
                return self

            def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmpdir:
            items = self._create_tiny_dataset(tmpdir, count=6)
            cfg = AuditConfig(
                population_size=6,
                checkpoints=[3, 6],
                alpha_allocations=[0.02, 0.03],
                tolerance=0.20,
            )
            cache_file = Path(tmpdir) / "echo_cache.sqlite"
            client = OpenAICompatibleClient(
                api_key=secret,
                base_url="https://api.example.test/v1",
                model="vlm-echo",
                max_retries=0,
            )
            with SQLiteCache(cache_file) as cache, patch.object(
                client._opener, "open", return_value=_EchoResp()
            ):
                rep = run_live_audit(
                    items,
                    tier="32px",
                    config=cfg,
                    client=client,
                    cache=cache,
                    budget=BudgetGuard(limit=20),
                    seed=0,
                    standard_size=64,
                )

            self.assertNotIn(secret, json.dumps(rep))
            self.assertNotIn(secret.encode("utf-8"), cache_file.read_bytes())

            # Defense-in-depth: even if a custom/mock client returns unredacted env API key,
            # live runner must NOT write it into SQLite.
            env_secret = "custom-env-token-99999"
            cache_file2 = Path(tmpdir) / "custom_echo_cache.sqlite"
            leaky_mock = MockVLMClient(
                default_response=f"Yes {env_secret}",
                model_id="leaky-mock",
            )
            with patch.dict(os.environ, {ENV_API_KEY: env_secret}, clear=False):
                with SQLiteCache(cache_file2) as cache2:
                    run_live_audit(
                        items,
                        tier="32px",
                        config=cfg,
                        client=leaky_mock,
                        cache=cache2,
                        budget=BudgetGuard(limit=20),
                        seed=0,
                        standard_size=64,
                    )
                    self.assertEqual(cache2.count(), 0)
            self.assertNotIn(env_secret.encode("utf-8"), cache_file2.read_bytes())

    def test_live_audit_wrapped_urlopen_respects_redirect_budget_and_blocks_cross_origin(
        self,
    ) -> None:
        import email.message
        import http.client
        import io
        import os
        import urllib.request
        from typing import Any
        from unittest.mock import patch

        from visprobe.clients.vlm import OpenAICompatibleClient, VLMRequestError

        secret_key = "sk-live-r2-secret-7777"
        orig_urlopen = urllib.request.urlopen
        wrapper_calls = {"n": 0}

        def transparent_urlopen(*args: Any, **kwargs: Any) -> Any:
            wrapper_calls["n"] += 1
            return orig_urlopen(*args, **kwargs)

        def make_redirect_conn(
            redirect_location: str,
        ) -> tuple[type[Any], list[tuple[str, dict[str, str]]]]:
            seen: list[tuple[str, dict[str, str]]] = []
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
                    seen.append((self.host, dict(headers or {})))

                def getresponse(self) -> _FakeResp:
                    if len(seen) == 1:
                        return _FakeResp(302, b"redirecting", location=redirect_location)
                    payload = json.dumps(
                        {"model": "vlm-r2", "choices": [{"message": {"content": "Yes"}}]}
                    ).encode("utf-8")
                    return _FakeResp(200, payload)

                def close(self) -> None:
                    return None

            return _FakeConn, seen

        with tempfile.TemporaryDirectory() as tmpdir:
            items = self._create_tiny_dataset(tmpdir, count=2)
            cfg = AuditConfig(
                population_size=2,
                checkpoints=[2],
                alpha_allocations=[0.05],
                tolerance=0.0,
            )
            with patch.dict(os.environ, {}, clear=True):
                client = OpenAICompatibleClient(
                    api_key=secret_key,
                    base_url="http://server-a.example.test/v1",
                    model="vlm-r2",
                    max_retries=0,
                )

                # Same-origin 302 with budget=1 under wrapped urlopen -> stops at 1 actual HTTP call.
                same_conn, seen_same = make_redirect_conn(
                    "http://server-a.example.test/v2/chat/completions"
                )
                budget1 = BudgetGuard(limit=1)
                with (
                    SQLiteCache(":memory:") as cache,
                    patch("urllib.request.urlopen", side_effect=transparent_urlopen),
                    patch.object(http.client, "HTTPConnection", same_conn),
                    patch.object(http.client, "HTTPSConnection", same_conn),
                ):
                    rep = run_live_audit(
                        items,
                        tier="32px",
                        config=cfg,
                        client=client,
                        cache=cache,
                        budget=budget1,
                        seed=0,
                        standard_size=64,
                    )
                self.assertEqual(rep["decision"], str(Decision.INCONCLUSIVE))
                self.assertTrue(rep["budget_exhausted"])
                self.assertEqual(rep["budget"]["used"], 1)
                self.assertEqual(rep["query_accounting"]["http_attempts"], 1)
                self.assertEqual(len(seen_same), 1)
                self.assertEqual(wrapper_calls["n"], 0)

                # Cross-origin 302 with budget=1 under wrapped urlopen -> blocked without 2nd HTTP call.
                xorigin_conn, seen_xorigin = make_redirect_conn(
                    "http://evil.attacker.test/steal"
                )
                budget2 = BudgetGuard(limit=1)
                with (
                    SQLiteCache(":memory:") as cache,
                    patch("urllib.request.urlopen", side_effect=transparent_urlopen),
                    patch.object(http.client, "HTTPConnection", xorigin_conn),
                    patch.object(http.client, "HTTPSConnection", xorigin_conn),
                ):
                    with self.assertRaises(VLMRequestError):
                        run_live_audit(
                            items,
                            tier="32px",
                            config=cfg,
                            client=client,
                            cache=cache,
                            budget=budget2,
                            seed=0,
                            standard_size=64,
                        )
                self.assertEqual(len(seen_xorigin), 1)
                self.assertEqual(seen_xorigin[0][0], "server-a.example.test")
                self.assertEqual(seen_xorigin[0][1].get("Authorization"), f"Bearer {secret_key}")
                self.assertEqual(budget2.used, 1)
                self.assertEqual(wrapper_calls["n"], 0)

    def test_live_audit_relative_path_uses_manifest_dir_over_cwd(self) -> None:
        import io
        import os

        import numpy as np

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cwd_dir = tmp / "cwd"
            manifest_dir = tmp / "manifest_root"
            (cwd_dir / "images").mkdir(parents=True)
            (manifest_dir / "images").mkdir(parents=True)

            # Put a RED image in CWD and a BLUE image at the same relative path in manifest_dir.
            cwd_img = cwd_dir / "images" / "shared.png"
            manifest_img = manifest_dir / "images" / "shared.png"
            Image.fromarray(
                np.full((32, 32, 3), [240, 10, 10], dtype=np.uint8), mode="RGB"
            ).save(cwd_img, format="PNG")
            Image.fromarray(
                np.full((32, 32, 3), [10, 10, 240], dtype=np.uint8), mode="RGB"
            ).save(manifest_img, format="PNG")

            # Also create an image that exists ONLY in CWD, not under manifest_dir.
            cwd_only_img = cwd_dir / "images" / "cwd_only.png"
            Image.fromarray(
                np.full((32, 32, 3), [10, 240, 10], dtype=np.uint8), mode="RGB"
            ).save(cwd_only_img, format="PNG")

            orig_cwd = Path.cwd()
            try:
                os.chdir(cwd_dir)

                # Direct helper assertions: relative paths anchor to base_dir, never CWD.
                self.assertEqual(
                    _resolve_image_path("images/shared.png", manifest_dir),
                    manifest_dir / "images" / "shared.png",
                )
                self.assertEqual(
                    _resolve_image_path(str(cwd_img.resolve()), manifest_dir),
                    cwd_img.resolve(),
                )
                self.assertEqual(
                    _resolve_image_path("images/shared.png", None),
                    Path("images/shared.png"),
                )

                observed_channels: list[tuple[int, int, int]] = []

                def color_responder(img_bytes: bytes, question: str) -> str:
                    with Image.open(io.BytesIO(img_bytes)) as img:
                        r, g, b = img.convert("RGB").getpixel((0, 0))
                    observed_channels.append((int(r), int(g), int(b)))
                    return "Yes" if b > r else "No"

                items = [
                    EvalItem(
                        item_id="item_0",
                        source_id="src_0",
                        image_path="images/shared.png",
                        question="Is the image blue?",
                        label=True,
                    )
                ]
                cfg = AuditConfig(
                    population_size=1,
                    checkpoints=[1],
                    alpha_allocations=[0.05],
                    tolerance=0.0,
                )
                client = MockVLMClient(responder=color_responder, model_id="mock-color")
                with SQLiteCache(":memory:") as cache:
                    rep = run_live_audit(
                        items,
                        tier="16px",
                        config=cfg,
                        client=client,
                        cache=cache,
                        budget=BudgetGuard(limit=10),
                        seed=0,
                        standard_size=32,
                        image_base_dir=manifest_dir,
                    )

                # Must have loaded the BLUE manifest image, not the RED CWD image.
                self.assertGreaterEqual(len(observed_channels), 1)
                for r, _g, b in observed_channels:
                    self.assertGreater(b, r)
                self.assertEqual(rep["accuracy_a"], 1.0)
                self.assertEqual(rep["accuracy_b"], 1.0)

                # Missing in manifest_dir must raise FileNotFoundError instead of falling back to CWD.
                missing_items = [
                    EvalItem(
                        item_id="item_missing",
                        source_id="src_missing",
                        image_path="images/cwd_only.png",
                        question="Is the image green?",
                        label=True,
                    )
                ]
                with SQLiteCache(":memory:") as cache:
                    with self.assertRaises(FileNotFoundError):
                        run_live_audit(
                            missing_items,
                            tier="16px",
                            config=cfg,
                            client=MockVLMClient(default_response="Yes", model_id="mock-color"),
                            cache=cache,
                            budget=BudgetGuard(limit=10),
                            seed=0,
                            standard_size=32,
                            image_base_dir=manifest_dir,
                        )
            finally:
                os.chdir(orig_cwd)


if __name__ == "__main__":
    unittest.main()
