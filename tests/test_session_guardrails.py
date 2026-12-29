"""Guardrail unit tests for AuditSession, unified ledger evaluation, and tool dispatch."""

from __future__ import annotations

import json
import unittest

from visprobe.agent.tools import TOOL_NAMES, dispatch_tool, get_tool_schemas
from visprobe.audit.budget import BudgetExceededError
from visprobe.audit.replay import FrozenRecord
from visprobe.audit.session import (
    SHARED_PERMUTATION_RATIONALE,
    AuditSession,
    GuardrailViolationError,
)
from visprobe.demo_data import generate_synthetic_frozen_records
from visprobe.experiments.baselines import (
    DEFAULT_CHECKPOINTS,
    DEFAULT_MULTI_TIER_ALPHAS,
    DEFAULT_TIER_ORDER,
)
from visprobe.stats.sequential import (
    AlphaBudgetExceededError,
    AuditConfig,
    TierAlphaLedger,
    evaluate_checkpoint_with_ledger,
)


def _make_demo_session(
    *,
    call_budget: int = 600,
    seed: int = 42,
    valid_parse_rate: float = 1.0,
    health_check_sample_size: int | None = None,
) -> AuditSession:
    records = generate_synthetic_frozen_records(population_size=400, seed=42)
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
        health_check_sample_size=health_check_sample_size,
        valid_parse_rate=valid_parse_rate,
    )


class TestUnifiedLedgerEvaluation(unittest.TestCase):
    """Verify unified evaluate+spend entry point (closing Astra P2-1)."""

    def test_unified_evaluate_matches_ledger_and_rejects_mismatch_or_duplicate(self) -> None:
        ledger = TierAlphaLedger(
            {"256px": [0.01, 0.015], "128px": [0.01, 0.015]},
            global_alpha=0.05,
        )
        cfg_ok = ledger.build_tier_config("256px", population_size=400, checkpoints=[100, 200])
        res, rec = evaluate_checkpoint_with_ledger(
            ledger,
            tier_id="256px",
            config=cfg_ok,
            n=100,
            k=0,
            checkpoint_index=0,
        )
        self.assertEqual(res.alpha_used, rec.alpha_spent)
        self.assertEqual(rec.alpha_spent, 0.01)
        self.assertTrue(ledger.is_spent("256px", 0))

        # Duplicate evaluation of same checkpoint MUST be rejected without extra spend.
        spent_before = ledger.total_spent
        with self.assertRaises(AlphaBudgetExceededError):
            ledger.evaluate_checkpoint("256px", cfg_ok, n=100, k=0, checkpoint_index=0)
        self.assertEqual(ledger.total_spent, spent_before)

        # Mismatched config alpha vs ledger allocation MUST be rejected before spend.
        cfg_bad = AuditConfig(
            population_size=400,
            checkpoints=[100, 200],
            alpha_allocations=[0.02, 0.015],
            alpha_budget=0.05,
        )
        with self.assertRaises(ValueError):
            ledger.evaluate_checkpoint("128px", cfg_bad, n=100, k=0, checkpoint_index=0)
        self.assertFalse(ledger.is_spent("128px", 0))


class TestAuditSessionGuardrails(unittest.TestCase):
    """Verify every deterministic guardrail in AuditSession."""

    def test_shared_permutation_locked_by_seed_and_input_order_independent(self) -> None:
        recs_a = generate_synthetic_frozen_records(population_size=400, seed=42)
        recs_b = list(reversed(recs_a))

        s1 = AuditSession(
            recs_a,
            tier_checkpoints=DEFAULT_CHECKPOINTS,
            tier_alpha_allocations=DEFAULT_MULTI_TIER_ALPHAS,
            call_budget=600,
            seed=7,
        )
        s2 = AuditSession(
            recs_b,
            tier_checkpoints=DEFAULT_CHECKPOINTS,
            tier_alpha_allocations=DEFAULT_MULTI_TIER_ALPHAS,
            call_budget=600,
            seed=7,
        )
        self.assertEqual(s1._ordered_item_ids, s2._ordered_item_ids)
        self.assertEqual(s1.sample_next_checkpoint("256px"), s2.sample_next_checkpoint("256px"))

        # Inconsistent baseline a_correct across tiers MUST be rejected.
        corrupted = [
            FrozenRecord("item_0", "256px", True, True),
            FrozenRecord("item_1", "256px", True, True),
            FrozenRecord("item_0", "128px", False, False),  # mismatch!
            FrozenRecord("item_1", "128px", True, True),
        ]
        with self.assertRaises(ValueError):
            AuditSession(
                corrupted,
                tier_checkpoints=[1, 2],
                tier_alpha_allocations={"256px": [0.01, 0.015], "128px": [0.01, 0.015]},
                call_budget=20,
                seed=0,
            )

    def test_peeking_unsampled_items_rejected_and_prefix_sealed(self) -> None:
        session = _make_demo_session(seed=42)

        # 1) Inspecting regressions before sampling any items MUST be rejected.
        with self.assertRaises(GuardrailViolationError) as ctx:
            session.inspect_regressions("96px", limit=5)
        self.assertEqual(ctx.exception.code, "NO_SAMPLED_ITEMS")

        # Tool dispatch returns structured error without crashing.
        err = dispatch_tool(session, "inspect_regressions", {"tier_id": "96px", "limit": 5})
        self.assertFalse(err["ok"])
        self.assertEqual(err["error_code"], "NO_SAMPLED_ITEMS")

        # 2) get_audit_state MUST NOT expose population truth K or item IDs.
        state = session.get_audit_state()
        state_json = json.dumps(state)
        self.assertNotIn("synthetic_item_", state_json)
        self.assertNotIn("true_regressions_K", state_json)

        # 3) After sampling checkpoint 0 (n=100), inspect_regressions MUST ONLY inspect [:100].
        session.sample_next_checkpoint("96px")
        insp = session.inspect_regressions("96px", limit=50)
        allowed_ids = set(session._ordered_item_ids[:100])
        unsampled_ids = set(session._ordered_item_ids[100:])
        self.assertEqual(insp["n_sampled"], 100)
        self.assertGreater(insp["returned_count"], 0)
        for row in insp["regressions"]:
            self.assertLess(row["sample_position"], 100)
            self.assertIn(row["item_id"], allowed_ids)
            self.assertNotIn(row["item_id"], unsampled_ids)

        # Confirm unsampled pool actually has regressions that were NOT revealed.
        unsampled_regs = sum(
            1 for r in session._tier_records["96px"][100:] if r.is_regression
        )
        self.assertGreater(unsampled_regs, 0)
        self.assertEqual(
            insp["total_regressions_in_sampled"],
            sum(1 for r in session._tier_records["96px"][:100] if r.is_regression),
        )

    def test_skipping_checkpoints_rejected(self) -> None:
        session = _make_demo_session(seed=42)

        # Evaluating before sampling checkpoint 0 MUST be rejected.
        with self.assertRaises(GuardrailViolationError) as ctx1:
            session.evaluate_checkpoint("128px")
        self.assertEqual(ctx1.exception.code, "CHECKPOINT_NOT_SAMPLED")

        # Sampling checkpoint 0 then immediately sampling checkpoint 1 without evaluating MUST be rejected.
        session.sample_next_checkpoint("128px")
        used_after_cp0 = session.budget.used
        with self.assertRaises(GuardrailViolationError) as ctx2:
            session.sample_next_checkpoint("128px")
        self.assertEqual(ctx2.exception.code, "PENDING_EVALUATION")
        self.assertEqual(session.budget.used, used_after_cp0)

        # Attempting to pass a checkpoint_index argument via tool dispatch is rejected.
        res = dispatch_tool(
            session,
            "sample_next_checkpoint",
            {"tier_id": "128px", "checkpoint_index": 2},
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_code"], "INVALID_ARGUMENTS")

    def test_duplicate_evaluation_rejected_without_double_alpha_spend(self) -> None:
        session = _make_demo_session(seed=42)
        session.sample_next_checkpoint("128px")
        eval1 = session.evaluate_checkpoint("128px")
        alpha_after_first = session.ledger.total_spent
        self.assertEqual(eval1["alpha_used"], eval1["alpha_spent_in_ledger"])

        with self.assertRaises(GuardrailViolationError) as ctx:
            session.evaluate_checkpoint("128px")
        self.assertIn(ctx.exception.code, {"DUPLICATE_EVALUATION", "TIER_ALREADY_DECIDED"})
        self.assertEqual(session.ledger.total_spent, alpha_after_first)
        self.assertEqual(len(session.ledger.history), 1)

    def test_alpha_overspend_rejected_at_session_init(self) -> None:
        records = generate_synthetic_frozen_records(population_size=400, seed=42)
        with self.assertRaises(AlphaBudgetExceededError):
            AuditSession(
                records,
                tier_checkpoints=[100, 150, 200],
                tier_alpha_allocations={
                    "256px": [0.010, 0.015, 0.025],
                    "128px": [0.010, 0.015, 0.025],
                    "96px": [0.010, 0.015, 0.025],
                },
                global_alpha=0.05,
                call_budget=600,
                seed=0,
            )

    def test_budget_overspend_rejected_atomically_and_baseline_cache_reused(self) -> None:
        # Budget 150 cannot afford first checkpoint of n=100 (needs 100 A + 100 B = 200 calls).
        tight = _make_demo_session(call_budget=150, seed=42)
        with self.assertRaises(BudgetExceededError):
            tight.sample_next_checkpoint("256px")
        # Atomic: budget used, cache, and n_sampled remain untouched.
        self.assertEqual(tight.budget.used, 0)
        self.assertEqual(tight.get_audit_state()["baseline_a_cached_count"], 0)
        self.assertEqual(tight.get_audit_state()["tiers"]["256px"]["n_sampled"], 0)

        # Health check exceeding remaining budget is also rejected atomically.
        tiny = _make_demo_session(call_budget=5, seed=42)
        with self.assertRaises(BudgetExceededError):
            tiny.run_health_check()
        self.assertEqual(tiny.budget.used, 0)
        self.assertIsNone(tiny.get_audit_state()["health_check"])

        # Baseline-A cache reuse: tier 1 uses 200 calls, tier 2 at n=100 uses only 100 B calls + 100 A cache hits!
        s = _make_demo_session(call_budget=300, seed=42)
        hc = s.run_health_check()
        self.assertEqual(hc["sample_size"], 20)
        self.assertEqual(hc["new_calls_used"], 20)
        r1 = s.sample_next_checkpoint("256px")
        self.assertEqual(r1["new_a_calls"], 80)
        self.assertEqual(r1["cached_a_hits"], 20)
        self.assertEqual(r1["new_b_calls"], 100)
        self.assertEqual(r1["total_new_calls"], 180)
        self.assertEqual(s.budget.used, 200)
        s.evaluate_checkpoint("256px")

        r2 = s.sample_next_checkpoint("128px")
        self.assertEqual(r2["new_a_calls"], 0)
        self.assertEqual(r2["cached_a_hits"], 100)
        self.assertEqual(r2["new_b_calls"], 100)
        self.assertEqual(r2["total_new_calls"], 100)
        self.assertEqual(s.budget.used, 300)
        self.assertEqual(s.budget.remaining, 0)
        s.evaluate_checkpoint("128px")

        # Now budget is 0: sampling 96px (needs 100 B calls) MUST fail atomically.
        with self.assertRaises(BudgetExceededError):
            s.sample_next_checkpoint("96px")
        self.assertEqual(s.budget.used, 300)

    def test_premature_finalize_rejected_and_valid_finalize_allowed(self) -> None:
        # 1) Premature at start (budget 600, all tiers undecided and affordable).
        s = _make_demo_session(call_budget=600, seed=42)
        with self.assertRaises(GuardrailViolationError) as ctx1:
            s.finalize_audit("too early")
        self.assertEqual(ctx1.exception.code, "PREMATURE_FINALIZE")
        self.assertFalse(s.is_finalized)

        # 2) Premature when sampled checkpoint awaits evaluation (even if budget=0!).
        s_exact = _make_demo_session(call_budget=200, seed=42)
        s_exact.sample_next_checkpoint("256px")
        self.assertEqual(s_exact.budget.remaining, 0)
        with self.assertRaises(GuardrailViolationError) as ctx2:
            s_exact.finalize_audit("forgot to evaluate")
        self.assertEqual(ctx2.exception.code, "PREMATURE_FINALIZE")

        # After evaluating 256px, remaining budget=0 cannot afford 128px or 96px -> finalize ALLOWED.
        s_exact.evaluate_checkpoint("256px")
        report = s_exact.finalize_audit("budget exhausted cleanly")
        self.assertTrue(s_exact.is_finalized)
        self.assertEqual(report["tiers"]["128px"]["decision"], "INCONCLUSIVE")
        self.assertEqual(report["tiers"]["96px"]["decision"], "INCONCLUSIVE")
        self.assertEqual(
            report["session_metadata"]["shared_permutation_rationale"],
            SHARED_PERMUTATION_RATIONALE,
        )

        # 3) Post-finalize mutating tool calls MUST be rejected.
        with self.assertRaises(GuardrailViolationError) as ctx3:
            s_exact.finalize_audit("second finalize")
        self.assertEqual(ctx3.exception.code, "SESSION_ALREADY_FINALIZED")
        with self.assertRaises(GuardrailViolationError) as ctx4:
            s_exact.sample_next_checkpoint("128px")
        self.assertEqual(ctx4.exception.code, "SESSION_ALREADY_FINALIZED")

        # 4) Unhealthy health check allows safe early finalize with INCONCLUSIVE.
        s_bad = _make_demo_session(call_budget=600, seed=42, valid_parse_rate=0.50)
        hc = s_bad.run_health_check()
        self.assertEqual(hc["status"], "UNHEALTHY")
        abort_report = s_bad.finalize_audit("aborted due to low parse rate")
        self.assertTrue(s_bad.is_finalized)
        for tid in DEFAULT_TIER_ORDER:
            self.assertEqual(abort_report["tiers"][tid]["decision"], "INCONCLUSIVE")
            self.assertEqual(
                abort_report["tiers"][tid]["stopped_reason"],
                "aborted_unhealthy_environment",
            )

    def test_health_check_locked_prevents_selective_early_finalize(self) -> None:
        """Regression test for P1-1: health check cannot be re-run or resized after sampling."""
        # Repro scenario: default synthetic data, seed=10, budget=600.
        session = _make_demo_session(call_budget=600, seed=10)
        self.assertEqual(session.health_check_sample_size, 20)
        self.assertTrue(session.get_audit_state()["can_run_health_check"])

        # 1) Initial session-locked health check runs once and returns HEALTHY.
        hc_resp = dispatch_tool(session, "run_health_check", {})
        self.assertTrue(hc_resp["ok"])
        self.assertEqual(hc_resp["result"]["status"], "HEALTHY")
        self.assertEqual(hc_resp["result"]["sample_size"], 20)
        self.assertFalse(session.get_audit_state()["can_run_health_check"])

        # 2) Repeating health check before sampling MUST be rejected.
        repeat_before = dispatch_tool(session, "run_health_check", {})
        self.assertFalse(repeat_before["ok"])
        self.assertEqual(repeat_before["error_code"], "HEALTH_CHECK_ALREADY_RUN")

        # 3) Sample and evaluate 128px checkpoint 0 (n=100, CONTINUE, 400 calls remaining).
        s_resp = dispatch_tool(session, "sample_next_checkpoint", {"tier_id": "128px"})
        self.assertTrue(s_resp["ok"])
        e_resp = dispatch_tool(session, "evaluate_checkpoint", {"tier_id": "128px"})
        self.assertTrue(e_resp["ok"])
        self.assertEqual(e_resp["result"]["decision"], "CONTINUE")
        self.assertEqual(session.budget.remaining, 400)

        # 4) Attempting to pass sample_size=1 via public tool MUST be rejected.
        shrink_resp = dispatch_tool(session, "run_health_check", {"sample_size": 1})
        self.assertFalse(shrink_resp["ok"])
        self.assertEqual(shrink_resp["error_code"], "INVALID_ARGUMENTS")

        # 5) Attempting to re-run health check after sampling MUST be rejected and preserve HEALTHY.
        rerun_resp = dispatch_tool(session, "run_health_check", {})
        self.assertFalse(rerun_resp["ok"])
        self.assertEqual(rerun_resp["error_code"], "HEALTH_CHECK_ALREADY_RUN")
        self.assertEqual(session.get_audit_state()["health_check"]["status"], "HEALTHY")

        # 6) Premature finalize MUST remain blocked while budget can afford checkpoints.
        fin_resp = dispatch_tool(session, "finalize_audit", {"summary_notes": "selective abort"})
        self.assertFalse(fin_resp["ok"])
        self.assertEqual(fin_resp["error_code"], "PREMATURE_FINALIZE")
        self.assertFalse(session.is_finalized)

        # 7) Skipping health check initially and calling it AFTER sampling starts MUST also fail.
        session_no_hc = _make_demo_session(call_budget=600, seed=10)
        self.assertTrue(
            dispatch_tool(session_no_hc, "sample_next_checkpoint", {"tier_id": "128px"})["ok"]
        )
        self.assertFalse(session_no_hc.get_audit_state()["can_run_health_check"])
        late_hc = dispatch_tool(session_no_hc, "run_health_check", {})
        self.assertFalse(late_hc["ok"])
        self.assertEqual(late_hc["error_code"], "HEALTH_CHECK_AFTER_SAMPLING")
        self.assertIsNone(session_no_hc.get_audit_state()["health_check"])

        # 8) Session-preset health_check_sample_size is honored and bounded at init.
        custom_hc = _make_demo_session(call_budget=600, seed=10, health_check_sample_size=15)
        self.assertEqual(custom_hc.run_health_check()["sample_size"], 15)
        for bad_size in (0, -5, 41):
            with self.assertRaises(ValueError):
                _make_demo_session(call_budget=600, seed=10, health_check_sample_size=bad_size)

    def test_unhealthy_blocks_further_sampling_but_allows_pending_eval_and_finalize(self) -> None:
        """Regression test for P1-1: UNHEALTHY forbids sampling and safe-tier PASS."""
        # Repro scenario: valid_parse_rate=0.1 -> UNHEALTHY.
        session = _make_demo_session(call_budget=600, seed=42, valid_parse_rate=0.1)
        hc_resp = dispatch_tool(session, "run_health_check", {})
        self.assertTrue(hc_resp["ok"])
        self.assertEqual(hc_resp["result"]["status"], "UNHEALTHY")

        # Cannot overwrite UNHEALTHY by running health check again.
        repeat_hc = dispatch_tool(session, "run_health_check", {})
        self.assertFalse(repeat_hc["ok"])
        self.assertEqual(repeat_hc["error_code"], "HEALTH_CHECK_ALREADY_RUN")

        # Continuing to sample after UNHEALTHY MUST be rejected without spending budget.
        used_before = session.budget.used
        sample_resp = dispatch_tool(session, "sample_next_checkpoint", {"tier_id": "256px"})
        self.assertFalse(sample_resp["ok"])
        self.assertEqual(sample_resp["error_code"], "SESSION_UNHEALTHY")
        self.assertEqual(session.budget.used, used_before)
        self.assertEqual(session.get_audit_state()["tiers"]["256px"]["n_sampled"], 0)
        self.assertFalse(
            session.get_audit_state()["tiers"]["256px"]["next_checkpoint_affordable"]
        )

        # Safe early finalize succeeds with all INCONCLUSIVE and no safe tier recommendation.
        fin_resp = dispatch_tool(
            session, "finalize_audit", {"summary_notes": "aborted after unhealthy check"}
        )
        self.assertTrue(fin_resp["ok"])
        report = fin_resp["result"]
        self.assertIsNone(report["recommended_most_aggressive_safe_tier"])
        for tid in DEFAULT_TIER_ORDER:
            self.assertEqual(report["tiers"][tid]["decision"], "INCONCLUSIVE")
            self.assertEqual(
                report["tiers"][tid]["stopped_reason"], "aborted_unhealthy_environment"
            )

        # Verify invariant: if a pending checkpoint exists alongside UNHEALTHY state,
        # sampling stays blocked, evaluate_checkpoint is permitted, and finalize requires eval first.
        pending_session = _make_demo_session(call_budget=600, seed=42)
        pending_session.sample_next_checkpoint("256px")
        pending_session._health_check_result = {"status": "UNHEALTHY", "sample_size": 20}
        with self.assertRaises(GuardrailViolationError) as samp_ctx:
            pending_session.sample_next_checkpoint("128px")
        self.assertEqual(samp_ctx.exception.code, "SESSION_UNHEALTHY")
        with self.assertRaises(GuardrailViolationError) as fin_ctx:
            pending_session.finalize_audit("before pending eval")
        self.assertEqual(fin_ctx.exception.code, "PREMATURE_FINALIZE")
        eval_res = pending_session.evaluate_checkpoint("256px")
        self.assertIn(eval_res["decision"], {"PASS", "FAIL", "CONTINUE", "INCONCLUSIVE"})
        final_rep = pending_session.finalize_audit("evaluated pending then aborted")
        self.assertTrue(pending_session.is_finalized)
        self.assertEqual(final_rep["tiers"]["128px"]["decision"], "INCONCLUSIVE")
        self.assertEqual(
            final_rep["tiers"]["128px"]["stopped_reason"], "aborted_unhealthy_environment"
        )

    def test_from_tier_configs_enforces_population_size_validation(self) -> None:
        """Regression test for P1-2: from_tier_configs rejects truncated/mismatched populations."""
        # Construct N=400 config where observing n=200, k=6 yields INCONCLUSIVE (p_pass=0.035303 > 0.025),
        # whereas silently rebuilding with N=200 turns it into a census PASS (k=6 <= 10).
        cfg_n400 = AuditConfig(
            population_size=400,
            checkpoints=[200],
            alpha_allocations=[0.05],
            tolerance=0.05,
            alpha_budget=0.05,
        )
        truncated_200 = [
            FrozenRecord(
                item_id=f"item_{i:04d}",
                tier="128px",
                a_correct=True,
                b_correct=(i >= 6),
            )
            for i in range(200)
        ]

        # 1) Truncated population (200 records vs configured N=400) MUST be rejected.
        with self.assertRaises(ValueError) as trunc_ctx:
            AuditSession.from_tier_configs(
                truncated_200,
                tier_configs={"128px": cfg_n400},
                global_alpha=0.05,
                call_budget=400,
                seed=0,
            )
        self.assertIn("400", str(trunc_ctx.exception))
        self.assertIn("200", str(trunc_ctx.exception))

        # 2) Oversized population (401 records vs configured N=400) MUST be rejected.
        oversized_401 = [
            FrozenRecord(f"item_{i:04d}", "128px", True, True) for i in range(401)
        ]
        with self.assertRaises(ValueError):
            AuditSession.from_tier_configs(
                oversized_401,
                tier_configs={"128px": cfg_n400},
                global_alpha=0.05,
                call_budget=400,
                seed=0,
            )

        # 3) Mismatched population_size across tier_configs (400 vs 200) MUST be rejected.
        cfg_n400_half = AuditConfig(
            population_size=400,
            checkpoints=[100, 200],
            alpha_allocations=[0.01, 0.015],
            tolerance=0.05,
            alpha_budget=0.025,
        )
        cfg_n200_half = AuditConfig(
            population_size=200,
            checkpoints=[100, 200],
            alpha_allocations=[0.01, 0.015],
            tolerance=0.05,
            alpha_budget=0.025,
        )
        full_400_two_tiers = generate_synthetic_frozen_records(population_size=400, seed=42)
        with self.assertRaises(ValueError) as mismatch_ctx:
            AuditSession.from_tier_configs(
                full_400_two_tiers,
                tier_configs={"256px": cfg_n400_half, "128px": cfg_n200_half},
                global_alpha=0.05,
                call_budget=600,
                seed=0,
            )
        self.assertIn("population_size", str(mismatch_ctx.exception))

        # 4) Missing tier or single-tier truncation MUST be rejected.
        missing_one = [
            rec
            for rec in full_400_two_tiers
            if not (rec.tier == "128px" and rec.item_id == "synthetic_item_0399")
        ]
        with self.assertRaises(ValueError):
            AuditSession.from_tier_configs(
                missing_one,
                tier_configs={"256px": cfg_n400_half, "128px": cfg_n400_half},
                global_alpha=0.05,
                call_budget=600,
                seed=0,
            )

        only_256 = [rec for rec in full_400_two_tiers if rec.tier == "256px"]
        with self.assertRaises(ValueError):
            AuditSession.from_tier_configs(
                only_256,
                tier_configs={"256px": cfg_n400_half, "128px": cfg_n400_half},
                global_alpha=0.05,
                call_budget=600,
                seed=0,
            )

        # 5) Exact N=400 population succeeds and preserves INCONCLUSIVE verdict at n=200, k=6.
        # Construct 400 items whose seed-locked first 200 items contain exactly 6 regressions.
        full_400 = [
            FrozenRecord(
                item_id=f"item_{i:04d}",
                tier="128px",
                a_correct=True,
                b_correct=(i >= 6),
            )
            for i in range(400)
        ]
        valid_session = AuditSession.from_tier_configs(
            full_400,
            tier_configs={"128px": cfg_n400},
            global_alpha=0.05,
            call_budget=400,
            seed=0,
        )
        self.assertEqual(valid_session.population_size, 400)
        self.assertEqual(valid_session.get_audit_state()["k_accept_max"], 20)
        # Reorder to guarantee exactly 6 regressions in sampled 200 items by picking 12 total
        # or testing evaluate directly on a deterministic population with 6 regressions in first 200.
        ordered_ids = valid_session._ordered_item_ids
        first_200_ids = set(ordered_ids[:200])
        chosen_reg_ids = set(ordered_ids[:6])
        exact_k6_records = [
            FrozenRecord(
                item_id=f"item_{i:04d}",
                tier="128px",
                a_correct=True,
                b_correct=(f"item_{i:04d}" not in chosen_reg_ids),
            )
            for i in range(400)
        ]
        assert len(first_200_ids) == 200
        k6_session = AuditSession.from_tier_configs(
            exact_k6_records,
            tier_configs={"128px": cfg_n400},
            global_alpha=0.05,
            call_budget=400,
            seed=0,
        )
        samp = k6_session.sample_next_checkpoint("128px")
        self.assertEqual(samp["n_sampled"], 200)
        self.assertEqual(samp["k_observed"], 6)
        ev = k6_session.evaluate_checkpoint("128px")
        self.assertEqual(ev["decision"], "INCONCLUSIVE")
        self.assertGreater(ev["p_value_pass"], 0.025)
        self.assertAlmostEqual(ev["p_value_pass"], 0.035303, places=5)


class TestToolSchemasAndInvalidToolDispatch(unittest.TestCase):
    """Verify tool JSON schemas and structured error handling for invalid calls."""

    def test_tool_schemas_contain_exact_six_tools(self) -> None:
        schemas = get_tool_schemas()
        self.assertEqual(len(schemas), 6)
        names = {s["function"]["name"] for s in schemas}
        self.assertEqual(names, TOOL_NAMES)
        self.assertEqual(
            names,
            {
                "get_audit_state",
                "run_health_check",
                "sample_next_checkpoint",
                "evaluate_checkpoint",
                "inspect_regressions",
                "finalize_audit",
            },
        )
        # Mutating returned copy must not affect subsequent calls.
        schemas[0]["function"]["name"] = "tampered"
        self.assertEqual({s["function"]["name"] for s in get_tool_schemas()}, TOOL_NAMES)

    def test_invalid_tools_and_illegal_arguments_return_structured_errors(self) -> None:
        session = _make_demo_session(call_budget=600, seed=42)

        bad_cases = [
            ("unknown_tool_xyz", {}, "UNKNOWN_TOOL"),
            (123, {}, "UNKNOWN_TOOL"),
            ("get_audit_state", {"extra": 1}, "INVALID_ARGUMENTS"),
            ("run_health_check", {"sample_size": 1}, "INVALID_ARGUMENTS"),
            ("run_health_check", {"sample_size": True}, "INVALID_ARGUMENTS"),
            ("run_health_check", {"sample_size": 0}, "INVALID_ARGUMENTS"),
            ("run_health_check", {"extra": "nope"}, "INVALID_ARGUMENTS"),
            ("sample_next_checkpoint", {}, "INVALID_ARGUMENTS"),
            ("sample_next_checkpoint", {"tier_id": "256px", "peek": True}, "INVALID_ARGUMENTS"),
            ("sample_next_checkpoint", {"tier_id": "nonexistent_tier"}, "UNKNOWN_TIER"),
            ("sample_next_checkpoint", "{not-valid-json", "INVALID_ARGUMENTS"),
            ("sample_next_checkpoint", "[1, 2, 3]", "INVALID_ARGUMENTS"),
            ("evaluate_checkpoint", {"tier_id": 256}, "INVALID_ARGUMENTS"),
            ("inspect_regressions", {"tier_id": "256px", "limit": False}, "INVALID_ARGUMENTS"),
            ("inspect_regressions", {"tier_id": "256px", "limit": 999}, "INVALID_ARGUMENTS"),
            ("finalize_audit", {}, "INVALID_ARGUMENTS"),
            ("finalize_audit", {"summary_notes": 42}, "INVALID_ARGUMENTS"),
        ]
        for tool_name, args, expected_code in bad_cases:
            with self.subTest(tool=tool_name, args=args):
                resp = dispatch_tool(session, tool_name, args)
                self.assertFalse(resp["ok"])
                self.assertEqual(resp["error_code"], expected_code)
                self.assertIsInstance(resp["error"], str)
                # Every error dict must be strictly JSON-serializable.
                json.dumps(resp)


if __name__ == "__main__":
    unittest.main()
