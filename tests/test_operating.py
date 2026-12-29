"""Mathematical unit tests for visprobe.stats.operating."""

from __future__ import annotations

import itertools
import math
import unittest
from fractions import Fraction

from visprobe.stats.operating import (
    compute_operating_point,
    scan_operating_characteristics,
)
from visprobe.stats.sequential import AuditConfig, Decision, evaluate_checkpoint


class TestOperatingDPExactness(unittest.TestCase):
    """Cross-verify exact DP against brute-force sequence enumeration and invariants."""

    def test_small_population_sequence_enumeration_matches_dp(self) -> None:
        # N=12 with 3 checkpoints; enumerate all C(12, K) binary sequences exactly.
        config = AuditConfig(
            population_size=12,
            tolerance=0.25,  # K_accept_max = 3
            checkpoints=[4, 7, 10],
            alpha_allocations=[0.010, 0.015, 0.025],
        )
        sweep = scan_operating_characteristics(config)
        self.assertEqual(len(sweep), 13)

        for K in range(config.population_size + 1):
            # Enumerate positions of the K marked items in a random permutation of length N.
            pass_by_cp = [0, 0, 0]
            fail_by_cp = [0, 0, 0]
            inc_count = 0
            total_n = 0
            total_seq = 0

            for marked_positions in itertools.combinations(range(config.population_size), K):
                total_seq += 1
                marked_set = set(marked_positions)
                for cp_idx, n_curr in enumerate(config.checkpoints):
                    k_obs = sum(1 for pos in marked_set if pos < n_curr)
                    dec = evaluate_checkpoint(config, n_curr, k_obs, cp_idx).decision
                    if dec is Decision.PASS:
                        pass_by_cp[cp_idx] += 1
                        total_n += n_curr
                        break
                    if dec is Decision.FAIL:
                        fail_by_cp[cp_idx] += 1
                        total_n += n_curr
                        break
                    if dec is Decision.INCONCLUSIVE:
                        inc_count += 1
                        total_n += n_curr
                        break

            pt = sweep.point_for_K(K)
            self.assertAlmostEqual(pt.probability_pass, sum(pass_by_cp) / total_seq, places=12)
            self.assertAlmostEqual(pt.probability_fail, sum(fail_by_cp) / total_seq, places=12)
            self.assertAlmostEqual(pt.probability_inconclusive, inc_count / total_seq, places=12)
            self.assertAlmostEqual(pt.expected_n, total_n / total_seq, places=12)
            for cp_idx in range(config.num_checkpoints):
                self.assertAlmostEqual(
                    pt.pass_by_checkpoint[cp_idx], pass_by_cp[cp_idx] / total_seq, places=12
                )
                self.assertAlmostEqual(
                    pt.fail_by_checkpoint[cp_idx], fail_by_cp[cp_idx] / total_seq, places=12
                )

    def test_N400_probabilities_sum_to_one_and_error_bounded_for_all_K(self) -> None:
        config = AuditConfig(
            population_size=400,
            tolerance=0.05,
            checkpoints=[100, 150, 200],
            alpha_allocations=[0.010, 0.015, 0.025],
        )
        sweep = scan_operating_characteristics(config)
        self.assertEqual(len(sweep), 401)

        prev_p_pass = 1.0
        prev_p_fail = 0.0
        for pt in sweep:
            total_prob = pt.probability_pass + pt.probability_fail + pt.probability_inconclusive
            self.assertAlmostEqual(total_prob, 1.0, places=12)
            self.assertAlmostEqual(sum(pt.stop_by_checkpoint), 1.0, places=12)
            self.assertGreaterEqual(pt.probability_pass, 0.0)
            self.assertGreaterEqual(pt.probability_fail, 0.0)
            self.assertGreaterEqual(pt.probability_inconclusive, 0.0)
            self.assertGreaterEqual(pt.expected_n, config.checkpoints[0] - 1e-12)
            self.assertLessEqual(pt.expected_n, config.checkpoints[-1] + 1e-12)

            # Independently select wrong-decision probability against known K_accept_max = 20.
            independent_error = pt.probability_fail if pt.K <= 20 else pt.probability_pass
            self.assertEqual(pt.p_decision_error, independent_error)

            # Decision error must be <= 0.05 (+ 1e-9 numerical tolerance) for every K.
            self.assertLessEqual(independent_error, 0.05 + 1e-9)
            # In fact, two-sided equal split guarantees each fixed-K error <= total_alpha / 2.
            self.assertLessEqual(independent_error, config.total_alpha / 2.0 + 1e-9)

            # Monotonicity under monotone sample-path coupling.
            self.assertLessEqual(pt.probability_pass, prev_p_pass + 1e-12)
            self.assertGreaterEqual(pt.probability_fail, prev_p_fail - 1e-12)
            prev_p_pass = pt.probability_pass
            prev_p_fail = pt.probability_fail

        self.assertLessEqual(sweep.max_decision_error, 0.05 + 1e-9)
        self.assertIn(sweep.worst_case_error_K, (config.k_accept_max, config.k_reject_min))

        # Independently verified worst-case boundary error rates at K=20 and K=21.
        self.assertAlmostEqual(sweep.point_for_K(20).probability_fail, 0.0086056595, places=9)
        self.assertAlmostEqual(sweep.point_for_K(21).probability_pass, 0.0146505719, places=9)
        self.assertAlmostEqual(sweep.max_false_fail, 0.0086056595, places=9)
        self.assertAlmostEqual(sweep.max_false_pass, 0.0146505719, places=9)

        # Extreme boundaries: K=0 stops immediately with PASS; K=N stops immediately with FAIL.
        pt_zero = sweep.point_for_K(0)
        self.assertEqual(pt_zero.probability_pass, 1.0)
        self.assertEqual(pt_zero.probability_fail, 0.0)
        self.assertEqual(pt_zero.probability_inconclusive, 0.0)
        self.assertAlmostEqual(pt_zero.expected_n, 100.0, places=12)

        pt_full = sweep.point_for_K(400)
        self.assertEqual(pt_full.probability_pass, 0.0)
        self.assertEqual(pt_full.probability_fail, 1.0)
        self.assertEqual(pt_full.probability_inconclusive, 0.0)
        self.assertAlmostEqual(pt_full.expected_n, 100.0, places=12)

    def test_exact_threshold_tie_operating_points(self) -> None:
        # Regression test for P1-1 impact on DP operating points.
        cfg_fail = AuditConfig(40, [1], [0.05], tolerance=0.025)
        pt_fail_40 = compute_operating_point(cfg_fail, 40)
        self.assertEqual(pt_fail_40.probability_fail, 1.0)
        self.assertEqual(pt_fail_40.probability_inconclusive, 0.0)
        self.assertAlmostEqual(compute_operating_point(cfg_fail, 1).probability_fail, 0.025, places=12)

        cfg_pass = AuditConfig(40, [1], [0.05], tolerance=0.95)
        pt_pass_0 = compute_operating_point(cfg_pass, 0)
        self.assertEqual(pt_pass_0.probability_pass, 1.0)
        self.assertEqual(pt_pass_0.probability_inconclusive, 0.0)
        self.assertAlmostEqual(compute_operating_point(cfg_pass, 39).probability_pass, 0.025, places=12)

    def test_independent_N14_decision_and_path_enumeration(self) -> None:
        # Independent exact rational decision boundaries + brute-force path enumeration
        # with early stopping and non-zero error probabilities in both directions.
        config = AuditConfig(
            population_size=14,
            checkpoints=[6, 10, 13],
            alpha_allocations=[0.016, 0.016, 0.018],
            tolerance=0.5,
        )
        k_accept = 7
        thresholds = [Fraction("0.008"), Fraction("0.008"), Fraction("0.009")]

        def exact_lower(k: int, N: int, K: int, n: int) -> Fraction:
            denom = math.comb(N, n)
            num = sum(math.comb(K, j) * math.comb(N - K, n - j) for j in range(0, k + 1))
            return Fraction(num, denom)

        def exact_upper(k: int, N: int, K: int, n: int) -> Fraction:
            denom = math.comb(N, n)
            num = sum(math.comb(K, j) * math.comb(N - K, n - j) for j in range(k, min(n, K) + 1))
            return Fraction(num, denom)

        # Precompute independent decision tables without calling evaluate_checkpoint.
        indep_decisions: list[list[Decision]] = []
        for cp_idx, (n_curr, thresh) in enumerate(zip(config.checkpoints, thresholds, strict=True)):
            is_final = cp_idx == len(config.checkpoints) - 1
            row: list[Decision] = []
            for k_obs in range(n_curr + 1):
                if exact_lower(k_obs, 14, k_accept + 1, n_curr) <= thresh:
                    row.append(Decision.PASS)
                elif exact_upper(k_obs, 14, k_accept, n_curr) <= thresh:
                    row.append(Decision.FAIL)
                elif is_final:
                    row.append(Decision.INCONCLUSIVE)
                else:
                    row.append(Decision.CONTINUE)
            indep_decisions.append(row)

        sweep = scan_operating_characteristics(config)
        for K in range(15):
            pass_count = 0
            fail_count = 0
            inc_count = 0
            total_n = 0
            total_seq = 0
            for marked_positions in itertools.combinations(range(14), K):
                total_seq += 1
                marked_set = set(marked_positions)
                for cp_idx, n_curr in enumerate(config.checkpoints):
                    k_obs = sum(1 for pos in marked_set if pos < n_curr)
                    dec = indep_decisions[cp_idx][k_obs]
                    if dec is Decision.PASS:
                        pass_count += 1
                        total_n += n_curr
                        break
                    if dec is Decision.FAIL:
                        fail_count += 1
                        total_n += n_curr
                        break
                    if dec is Decision.INCONCLUSIVE:
                        inc_count += 1
                        total_n += n_curr
                        break

            pt = sweep.point_for_K(K)
            self.assertAlmostEqual(pt.probability_pass, pass_count / total_seq, places=12)
            self.assertAlmostEqual(pt.probability_fail, fail_count / total_seq, places=12)
            self.assertAlmostEqual(pt.probability_inconclusive, inc_count / total_seq, places=12)
            self.assertAlmostEqual(pt.expected_n, total_n / total_seq, places=12)

        self.assertGreater(sweep.max_false_fail, 0.0)
        self.assertGreater(sweep.max_false_pass, 0.0)
        self.assertLessEqual(sweep.max_decision_error, config.total_alpha / 2.0 + 1e-12)

    def test_various_configs_error_bound_and_full_census_boundary(self) -> None:
        configs = [
            # Full census at final checkpoint: probability_inconclusive must be 0 everywhere.
            AuditConfig(
                population_size=60,
                tolerance=0.05,
                checkpoints=[20, 40, 60],
                alpha_allocations=[0.01, 0.015, 0.025],
            ),
            # Single checkpoint fixed-n design.
            AuditConfig(
                population_size=100,
                tolerance=0.10,
                checkpoints=[50],
                alpha_allocations=[0.05],
            ),
            # Zero tolerance (K_accept_max = 0).
            AuditConfig(
                population_size=40,
                tolerance=0.0,
                checkpoints=[15, 30],
                alpha_allocations=[0.02, 0.03],
            ),
            # Custom parameterized alpha_budget = 0.10.
            AuditConfig(
                population_size=80,
                tolerance=0.05,
                checkpoints=[25, 50],
                alpha_allocations=[0.04, 0.06],
                alpha_budget=0.10,
            ),
        ]

        for cfg in configs:
            with self.subTest(config=cfg):
                sweep = scan_operating_characteristics(cfg)
                self.assertEqual(len(sweep), cfg.population_size + 1)
                for pt in sweep:
                    self.assertAlmostEqual(
                        pt.probability_pass + pt.probability_fail + pt.probability_inconclusive,
                        1.0,
                        places=12,
                    )
                    self.assertLessEqual(pt.p_decision_error, cfg.alpha_budget + 1e-9)
                    if cfg.checkpoints[-1] == cfg.population_size:
                        self.assertAlmostEqual(pt.probability_inconclusive, 0.0, places=12)

    def test_subset_scan_and_invalid_K_rejected(self) -> None:
        cfg = AuditConfig(
            population_size=400,
            checkpoints=[100, 150, 200],
            alpha_allocations=[0.010, 0.015, 0.025],
        )
        sub = scan_operating_characteristics(cfg, k_values=[0, 20, 21, 400])
        self.assertEqual(len(sub), 4)
        self.assertEqual(sub.point_for_K(21).K, 21)

        single = compute_operating_point(cfg, 21)
        self.assertEqual(single, sub.point_for_K(21))

        with self.assertRaises(ValueError):
            compute_operating_point(cfg, -1)
        with self.assertRaises(ValueError):
            compute_operating_point(cfg, 401)
        with self.assertRaises(TypeError):
            compute_operating_point(cfg, False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            scan_operating_characteristics(cfg, k_values=[])


if __name__ == "__main__":
    unittest.main()
