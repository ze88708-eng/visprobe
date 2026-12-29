"""Unit tests for visprobe.stats.sequential."""

from __future__ import annotations

import math
import unittest
from dataclasses import FrozenInstanceError
from decimal import localcontext

from visprobe.stats.sequential import (
    AlphaBudgetExceededError,
    AuditConfig,
    Decision,
    TierAlphaLedger,
    compute_k_accept_max,
    evaluate_checkpoint,
)


class TestThresholdComputation(unittest.TestCase):
    """Verify K_accept_max = floor(tolerance * N) handles decimal products robustly."""

    def test_exact_decimal_products(self) -> None:
        cases = [
            (400, 0.05, 20),
            (399, 0.05, 19),
            (401, 0.05, 20),
            # Known IEEE-754 binary-float pitfalls: 0.29 * 100 = 28.999999999999996
            (100, 0.29, 29),
            (100, 0.58, 58),
            (100, 0.14, 14),
            (100, 0.07, 7),
            (300, 0.07, 21),
            (10, 0.05, 0),
            (100, 0.0, 0),
        ]
        for pop, tol, expected in cases:
            with self.subTest(N=pop, tolerance=tol):
                self.assertEqual(compute_k_accept_max(pop, tol), expected)

    def test_k_accept_max_invariant_under_low_precision_decimal_context(self) -> None:
        # Regression test for P1-3: external Decimal precision must not alter
        # compute_k_accept_max or a frozen AuditConfig's threshold/decisions.
        cfg = AuditConfig(399, [399], [0.05], tolerance=0.05)
        self.assertEqual(cfg.k_accept_max, 19)
        self.assertEqual(cfg.k_reject_min, 20)
        self.assertEqual(evaluate_checkpoint(cfg, 399, 20, 0).decision, Decision.FAIL)

        for prec in (1, 3):
            with self.subTest(decimal_prec=prec):
                with localcontext() as ctx:
                    ctx.prec = prec
                    self.assertEqual(compute_k_accept_max(399, 0.05), 19)
                    self.assertEqual(cfg.k_accept_max, 19)
                    self.assertEqual(cfg.k_reject_min, 20)
                    self.assertEqual(evaluate_checkpoint(cfg, 399, 20, 0).decision, Decision.FAIL)

                    cfg_in_ctx = AuditConfig(399, [399], [0.05], tolerance=0.05)
                    self.assertEqual(cfg_in_ctx.k_accept_max, 19)
                    self.assertEqual(
                        evaluate_checkpoint(cfg_in_ctx, 399, 20, 0).decision,
                        Decision.FAIL,
                    )

        with self.assertRaises((AttributeError, FrozenInstanceError)):
            cfg._k_accept_max = 20  # type: ignore[misc]


class TestAuditConfigValidation(unittest.TestCase):
    """Verify AuditConfig accepts valid parameterized configs and rejects invalid ones."""

    def test_valid_default_and_custom_configs(self) -> None:
        cfg = AuditConfig(
            population_size=400,
            checkpoints=[100, 150, 200],
            alpha_allocations=[0.010, 0.015, 0.025],
        )
        self.assertEqual(cfg.tolerance, 0.05)
        self.assertEqual(cfg.alpha_budget, 0.05)
        self.assertEqual(cfg.k_accept_max, 20)
        self.assertEqual(cfg.k_reject_min, 21)
        self.assertEqual(cfg.checkpoints, (100, 150, 200))
        self.assertEqual(cfg.alpha_allocations, (0.010, 0.015, 0.025))
        self.assertAlmostEqual(cfg.total_alpha, 0.05, places=15)

        # Parameterized alpha_budget larger than 0.05 must be accepted (not hardcoded).
        custom = AuditConfig(
            population_size=200,
            checkpoints=[50, 100],
            alpha_allocations=[0.04, 0.06],
            tolerance=0.10,
            alpha_budget=0.10,
        )
        self.assertEqual(custom.k_accept_max, 20)
        self.assertAlmostEqual(custom.total_alpha, 0.10, places=15)

        # Float-sum rounding case: 0.016 + 0.017 + 0.017 == 0.05 in exact decimal.
        rounding_cfg = AuditConfig(
            population_size=400,
            checkpoints=[100, 150, 200],
            alpha_allocations=[0.016, 0.017, 0.017],
            alpha_budget=0.05,
        )
        self.assertAlmostEqual(rounding_cfg.total_alpha, 0.05, places=12)

        # Binary-float sum overflow case: 0.1 + 0.2 == 0.30000000000000004 in binary float,
        # but equals 0.3 exactly in decimal arithmetic.
        binary_sum_cfg = AuditConfig(
            population_size=400,
            checkpoints=[100, 200],
            alpha_allocations=[0.1, 0.2],
            alpha_budget=0.3,
        )
        self.assertEqual(binary_sum_cfg.total_alpha, 0.3)

    def test_rejects_invalid_population_and_tolerance(self) -> None:
        with self.assertRaises(ValueError):
            AuditConfig(population_size=0, checkpoints=[1], alpha_allocations=[0.05])
        with self.assertRaises(ValueError):
            AuditConfig(population_size=-10, checkpoints=[1], alpha_allocations=[0.05])
        with self.assertRaises(TypeError):
            AuditConfig(population_size=True, checkpoints=[1], alpha_allocations=[0.05])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=100, checkpoints=[50], alpha_allocations=[0.05], tolerance=-0.01
            )
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=100, checkpoints=[50], alpha_allocations=[0.05], tolerance=1.0
            )
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=100,
                checkpoints=[50],
                alpha_allocations=[0.05],
                tolerance=math.nan,
            )

    def test_rejects_invalid_checkpoints(self) -> None:
        # Empty checkpoints
        with self.assertRaises(ValueError):
            AuditConfig(population_size=400, checkpoints=[], alpha_allocations=[])
        # Non-increasing (duplicate)
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=400, checkpoints=[100, 100], alpha_allocations=[0.02, 0.03]
            )
        # Decreasing
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=400, checkpoints=[150, 100], alpha_allocations=[0.02, 0.03]
            )
        # Checkpoint <= 0
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=400, checkpoints=[0, 100], alpha_allocations=[0.02, 0.03]
            )
        # Checkpoint > N
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=400, checkpoints=[100, 401], alpha_allocations=[0.02, 0.03]
            )

    def test_rejects_invalid_alpha_allocations_and_budget(self) -> None:
        # Length mismatch
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=400,
                checkpoints=[100, 150, 200],
                alpha_allocations=[0.02, 0.03],
            )
        # Non-positive alpha
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=400,
                checkpoints=[100, 150],
                alpha_allocations=[0.0, 0.05],
            )
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=400,
                checkpoints=[100, 150],
                alpha_allocations=[-0.01, 0.05],
            )
        # Exceeds default 0.05 budget
        with self.assertRaises(AlphaBudgetExceededError):
            AuditConfig(
                population_size=400,
                checkpoints=[100, 150, 200],
                alpha_allocations=[0.02, 0.02, 0.02],
            )
        # Exceeds custom parameterized alpha_budget
        with self.assertRaises(AlphaBudgetExceededError):
            AuditConfig(
                population_size=400,
                checkpoints=[100, 150],
                alpha_allocations=[0.01, 0.015],
                alpha_budget=0.02,
            )
        # Invalid alpha_budget
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=400,
                checkpoints=[100],
                alpha_allocations=[0.05],
                alpha_budget=1.0,
            )
        with self.assertRaises(ValueError):
            AuditConfig(
                population_size=400,
                checkpoints=[100],
                alpha_allocations=[0.01],
                alpha_budget=0.0,
            )


class TestEvaluateCheckpoint(unittest.TestCase):
    """Verify exact checkpoint p-values, decisions, and guardrails."""

    def setUp(self) -> None:
        self.config = AuditConfig(
            population_size=400,
            tolerance=0.05,
            checkpoints=[100, 150, 200],
            alpha_allocations=[0.010, 0.015, 0.025],
        )

    def test_worked_example_N400_n100_k0_passes(self) -> None:
        res = evaluate_checkpoint(self.config, n=100, k=0, checkpoint_index=0)
        exact_p_pass = math.comb(379, 100) / math.comb(400, 100)

        self.assertAlmostEqual(res.p_value_pass, exact_p_pass, places=12)
        self.assertAlmostEqual(res.p_value_pass, 0.002, places=3)
        self.assertEqual(res.p_value_fail, 1.0)
        self.assertEqual(res.decision, Decision.PASS)
        self.assertEqual(res.alpha_used, 0.010)
        self.assertEqual(res.alpha_threshold, 0.005)
        self.assertEqual(res.cumulative_alpha_used, 0.010)
        self.assertFalse(res.is_final_checkpoint)

    def test_all_four_decisions_and_final_inconclusive(self) -> None:
        # Checkpoint 0: k=5 -> CONTINUE
        cont = evaluate_checkpoint(self.config, n=100, k=5, checkpoint_index=0)
        self.assertEqual(cont.decision, Decision.CONTINUE)
        self.assertFalse(cont.is_final_checkpoint)

        # Checkpoint 0: k=11 -> FAIL
        fail = evaluate_checkpoint(self.config, n=100, k=11, checkpoint_index=0)
        self.assertEqual(fail.decision, Decision.FAIL)
        self.assertLessEqual(fail.p_value_fail, fail.alpha_threshold)

        # Final checkpoint (index=2, n=200): k=10 -> INCONCLUSIVE (not CONTINUE)
        inc = evaluate_checkpoint(self.config, n=200, k=10, checkpoint_index=2)
        self.assertEqual(inc.decision, Decision.INCONCLUSIVE)
        self.assertTrue(inc.is_final_checkpoint)
        self.assertGreater(inc.p_value_pass, inc.alpha_threshold)
        self.assertGreater(inc.p_value_fail, inc.alpha_threshold)
        self.assertAlmostEqual(inc.cumulative_alpha_used, 0.05, places=15)

        # Final checkpoint: k=5 -> PASS, k=16 -> FAIL
        self.assertEqual(
            evaluate_checkpoint(self.config, n=200, k=5, checkpoint_index=2).decision,
            Decision.PASS,
        )
        self.assertEqual(
            evaluate_checkpoint(self.config, n=200, k=16, checkpoint_index=2).decision,
            Decision.FAIL,
        )

    def test_exact_tail_probability_equality_and_near_threshold_both_directions(self) -> None:
        # Regression test for P1-1 (FAIL direction): P(X >= 1 | N=40, K=1, n=1) == 1/40 == 0.025.
        cfg_fail_exact = AuditConfig(40, [1], [0.05], tolerance=0.025)
        r_fail = evaluate_checkpoint(cfg_fail_exact, 1, 1, 0)
        self.assertEqual(r_fail.decision, Decision.FAIL)
        self.assertEqual(r_fail.p_value_fail, 0.025)
        self.assertEqual(r_fail.alpha_threshold, 0.025)

        # Regression test for P1-1 (PASS direction): P(X <= 0 | N=40, K=39, n=1) == 1/40 == 0.025.
        cfg_pass_exact = AuditConfig(40, [1], [0.05], tolerance=0.95)
        r_pass = evaluate_checkpoint(cfg_pass_exact, 1, 0, 0)
        self.assertEqual(r_pass.decision, Decision.PASS)
        self.assertEqual(r_pass.p_value_pass, 0.025)
        self.assertEqual(r_pass.alpha_threshold, 0.025)

        # Exact equality when binary float alpha_j rounds DOWN (0.03 < 3/100 in IEEE-754):
        # exact tail is 3/200 == 0.015 == 0.03 / 2.
        cfg_fail_003 = AuditConfig(200, [1], [0.03], tolerance=0.015)
        r_fail_003 = evaluate_checkpoint(cfg_fail_003, 1, 1, 0)
        self.assertEqual(r_fail_003.decision, Decision.FAIL)
        self.assertEqual(r_fail_003.p_value_fail, 0.015)

        cfg_pass_003 = AuditConfig(200, [1], [0.03], tolerance=0.98)
        r_pass_003 = evaluate_checkpoint(cfg_pass_003, 1, 0, 0)
        self.assertEqual(r_pass_003.decision, Decision.PASS)
        self.assertEqual(r_pass_003.p_value_pass, 0.015)

        # Strictly ABOVE threshold (including 1 ULP and 1e-14 below 0.05): must NOT reject.
        for tight_alpha in (math.nextafter(0.05, 0.0), 0.04999999999999):
            with self.subTest(tight_alpha=tight_alpha):
                cfg_fail_above = AuditConfig(40, [1], [tight_alpha], tolerance=0.025)
                self.assertEqual(
                    evaluate_checkpoint(cfg_fail_above, 1, 1, 0).decision,
                    Decision.INCONCLUSIVE,
                )
                cfg_pass_above = AuditConfig(40, [1], [tight_alpha], tolerance=0.95)
                self.assertEqual(
                    evaluate_checkpoint(cfg_pass_above, 1, 0, 0).decision,
                    Decision.INCONCLUSIVE,
                )

        # Population-side strictly above threshold: P = 1/39 > 0.025 -> INCONCLUSIVE.
        self.assertEqual(
            evaluate_checkpoint(AuditConfig(39, [1], [0.05], tolerance=0.03), 1, 1, 0).decision,
            Decision.INCONCLUSIVE,
        )
        self.assertEqual(
            evaluate_checkpoint(AuditConfig(39, [1], [0.05], tolerance=0.95), 1, 0, 0).decision,
            Decision.INCONCLUSIVE,
        )

        # Strictly BELOW threshold (1 ULP above 0.05 and P = 1/41 < 0.025): must reject.
        loose_alpha = math.nextafter(0.05, 1.0)
        self.assertEqual(
            evaluate_checkpoint(
                AuditConfig(40, [1], [loose_alpha], tolerance=0.025, alpha_budget=0.06), 1, 1, 0
            ).decision,
            Decision.FAIL,
        )
        self.assertEqual(
            evaluate_checkpoint(
                AuditConfig(40, [1], [loose_alpha], tolerance=0.95, alpha_budget=0.06), 1, 0, 0
            ).decision,
            Decision.PASS,
        )
        self.assertEqual(
            evaluate_checkpoint(AuditConfig(41, [1], [0.05], tolerance=0.025), 1, 1, 0).decision,
            Decision.FAIL,
        )
        self.assertEqual(
            evaluate_checkpoint(AuditConfig(41, [1], [0.05], tolerance=0.96), 1, 0, 0).decision,
            Decision.PASS,
        )

    def test_mutual_exclusivity_invariant(self) -> None:
        # Coupling guarantees p_value_pass + p_value_fail >= 1 for every (n, k).
        for cp_idx, n in enumerate(self.config.checkpoints):
            for k in range(0, min(n, 30) + 1):
                res = evaluate_checkpoint(self.config, n=n, k=k, checkpoint_index=cp_idx)
                self.assertGreaterEqual(res.p_value_pass + res.p_value_fail, 1.0 - 1e-12)

    def test_rejects_mismatched_n_or_invalid_k_or_index(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_checkpoint(self.config, n=99, k=0, checkpoint_index=0)
        with self.assertRaises(ValueError):
            evaluate_checkpoint(self.config, n=100, k=-1, checkpoint_index=0)
        with self.assertRaises(ValueError):
            evaluate_checkpoint(self.config, n=100, k=101, checkpoint_index=0)
        with self.assertRaises(ValueError):
            evaluate_checkpoint(self.config, n=100, k=0, checkpoint_index=-1)
        with self.assertRaises(ValueError):
            evaluate_checkpoint(self.config, n=100, k=0, checkpoint_index=3)


class TestTierAlphaLedger(unittest.TestCase):
    """Verify multi-tier pre-allocation, tracking, and overspend rejection."""

    def test_preallocation_and_spend_tracking(self) -> None:
        allocs = {
            "256px": [0.0025, 0.00375, 0.00625],  # 0.0125
            "128px": [0.0050, 0.00750, 0.01250],  # 0.0250
            "96px": [0.0025, 0.00375, 0.00625],   # 0.0125
        }
        ledger = TierAlphaLedger(tier_allocations=allocs, global_alpha=0.05)

        # Mutating caller input after construction must not alter frozen ledger.
        allocs["128px"][0] = 0.99
        self.assertEqual(ledger.checkpoint_allocation("128px", 0), 0.0050)

        self.assertAlmostEqual(ledger.total_allocated, 0.05, places=15)
        self.assertAlmostEqual(ledger.total_spent, 0.0, places=15)
        self.assertAlmostEqual(ledger.remaining_global_alpha, 0.05, places=15)
        self.assertEqual(ledger.tiers, ("256px", "128px", "96px"))

        r1 = ledger.spend("128px", 0)
        self.assertEqual(r1.tier_id, "128px")
        self.assertEqual(r1.checkpoint_index, 0)
        self.assertEqual(r1.alpha_spent, 0.0050)
        self.assertTrue(ledger.is_spent("128px", 0))
        self.assertFalse(ledger.is_spent("128px", 1))
        self.assertAlmostEqual(ledger.tier_spent("128px"), 0.0050, places=15)
        self.assertAlmostEqual(ledger.tier_remaining("128px"), 0.0200, places=15)
        self.assertAlmostEqual(ledger.total_spent, 0.0050, places=15)
        self.assertAlmostEqual(ledger.remaining_global_alpha, 0.0450, places=15)

        r2 = ledger.spend("96px", 0)
        self.assertEqual(r2.alpha_spent, 0.0025)
        self.assertEqual(len(ledger.history), 2)
        self.assertAlmostEqual(ledger.total_spent, 0.0075, places=15)

        # Build tier-specific AuditConfig bound to tier's allocated share.
        cfg_128 = ledger.build_tier_config("128px", population_size=400, checkpoints=[100, 150, 200])
        self.assertEqual(cfg_128.alpha_allocations, (0.0050, 0.00750, 0.01250))
        self.assertAlmostEqual(cfg_128.alpha_budget, 0.0250, places=15)

    def test_rejects_overspend_at_init_and_runtime(self) -> None:
        # Total pre-allocation exceeds global_alpha -> rejected.
        with self.assertRaises(AlphaBudgetExceededError):
            TierAlphaLedger(
                tier_allocations={
                    "256px": [0.01, 0.02],
                    "128px": [0.01, 0.02],
                },
                global_alpha=0.05,
            )

        # Parameterized global_alpha rejected when exceeded.
        with self.assertRaises(AlphaBudgetExceededError):
            TierAlphaLedger(
                tier_allocations={"128px": [0.015, 0.010]},
                global_alpha=0.02,
            )

        ledger = TierAlphaLedger(
            tier_allocations={"128px": [0.01, 0.015], "96px": [0.01, 0.015]},
            global_alpha=0.05,
        )
        ledger.spend("128px", 0)

        # Double-spending the same (tier, checkpoint) -> rejected.
        with self.assertRaises(AlphaBudgetExceededError):
            ledger.spend("128px", 0)

        # Spending more than pre-allocated cell budget -> rejected.
        with self.assertRaises(AlphaBudgetExceededError):
            ledger.spend("128px", 1, amount=0.02)

        # Unknown tier or out-of-range checkpoint -> rejected.
        with self.assertRaises(KeyError):
            ledger.spend("unknown", 0)
        with self.assertRaises(ValueError):
            ledger.spend("128px", 2)
        with self.assertRaises(ValueError):
            ledger.spend("128px", 1, amount=0.0)

    def test_from_configs_validates_global_budget(self) -> None:
        cfg_a = AuditConfig(
            population_size=400,
            checkpoints=[100, 200],
            alpha_allocations=[0.01, 0.015],
            alpha_budget=0.025,
        )
        cfg_b = AuditConfig(
            population_size=400,
            checkpoints=[100, 200],
            alpha_allocations=[0.01, 0.015],
            alpha_budget=0.025,
        )
        ledger = TierAlphaLedger.from_configs({"a": cfg_a, "b": cfg_b}, global_alpha=0.05)
        self.assertAlmostEqual(ledger.total_allocated, 0.05, places=15)

        cfg_c = AuditConfig(
            population_size=400,
            checkpoints=[100, 200],
            alpha_allocations=[0.01, 0.02],
            alpha_budget=0.03,
        )
        with self.assertRaises(AlphaBudgetExceededError):
            TierAlphaLedger.from_configs({"a": cfg_a, "c": cfg_c}, global_alpha=0.05)

    def test_tiny_budget_exact_decimal_and_runtime_overspend_rejection(self) -> None:
        # Regression test for P1-2: fixed absolute tolerance must never allow
        # exceeding tiny or normal alpha budgets at init or runtime.
        with self.assertRaises(AlphaBudgetExceededError):
            AuditConfig(45, [22], [1e-12], tolerance=0.5, alpha_budget=1e-14)

        valid_1e12 = AuditConfig(45, [22], [1e-12], tolerance=0.5, alpha_budget=1e-12)
        with self.assertRaises(AlphaBudgetExceededError):
            TierAlphaLedger.from_configs({"a": valid_1e12}, global_alpha=1e-14)

        with self.assertRaises(AlphaBudgetExceededError):
            TierAlphaLedger({"a": [1e-12]}, global_alpha=1e-14)

        # Sub-1e-12 overspend on normal budgets must also be rejected strictly.
        with self.assertRaises(AlphaBudgetExceededError):
            AuditConfig(400, [100, 200], [0.025, 0.025 + 1e-13], alpha_budget=0.05)
        with self.assertRaises(AlphaBudgetExceededError):
            TierAlphaLedger({"a": [0.025], "b": [0.025 + 1e-13]}, global_alpha=0.05)

        # Valid tiny decimal sum: 1e-14 + 2e-14 == 3e-14 exactly.
        tiny_cfg = AuditConfig(45, [22, 30], [1e-14, 2e-14], tolerance=0.5, alpha_budget=3e-14)
        self.assertEqual(tiny_cfg.total_alpha, 3e-14)
        with self.assertRaises(AlphaBudgetExceededError):
            AuditConfig(
                45,
                [22, 30],
                [1e-14, math.nextafter(2e-14, math.inf)],
                tolerance=0.5,
                alpha_budget=3e-14,
            )

        # Runtime overspend rejection on tiny budget.
        tiny_ledger = TierAlphaLedger({"a": [1e-14]}, global_alpha=1e-14)
        for bad_amount in (1e-12, 1.1e-14, math.nextafter(1e-14, math.inf)):
            with self.subTest(bad_amount=bad_amount):
                with self.assertRaises(AlphaBudgetExceededError):
                    tiny_ledger.spend("a", 0, amount=bad_amount)
        rec = tiny_ledger.spend("a", 0)
        self.assertEqual(rec.alpha_spent, 1e-14)
        self.assertEqual(tiny_ledger.remaining_global_alpha, 0.0)
        with self.assertRaises(AlphaBudgetExceededError):
            tiny_ledger.spend("a", 0)

        # Runtime sub-1e-12 overspend rejection on normal budget.
        normal_ledger = TierAlphaLedger({"a": [0.01, 0.015]}, global_alpha=0.025)
        with self.assertRaises(AlphaBudgetExceededError):
            normal_ledger.spend("a", 0, amount=0.01 + 1e-13)

        # Exact decimal sum 0.1 + 0.2 == 0.3 across tiers and spend tracking.
        dec_ledger = TierAlphaLedger({"a": [0.1], "b": [0.2]}, global_alpha=0.3)
        self.assertEqual(dec_ledger.total_allocated, 0.3)
        dec_ledger.spend("a", 0)
        dec_ledger.spend("b", 0)
        self.assertEqual(dec_ledger.total_spent, 0.3)
        self.assertEqual(dec_ledger.remaining_global_alpha, 0.0)

        # build_tier_config succeeds even when exact decimal sum rounds down in float64.
        thirds = [0.05 / 3, 0.05 / 3, 0.05 / 3]
        thirds_ledger = TierAlphaLedger({"a": thirds}, global_alpha=0.05)
        thirds_cfg = thirds_ledger.build_tier_config("a", population_size=400, checkpoints=[100, 150, 200])
        self.assertLessEqual(thirds_cfg.alpha_budget, 0.05)


if __name__ == "__main__":
    unittest.main()
