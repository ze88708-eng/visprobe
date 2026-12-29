"""Mathematical unit tests for visprobe.stats.hypergeom."""

from __future__ import annotations

import itertools
import math
import unittest
from fractions import Fraction

import numpy as np

from visprobe.stats.hypergeom import (
    hypergeom_cdf,
    hypergeom_cdf_exact,
    hypergeom_pmf,
    hypergeom_pmf_array,
    hypergeom_pmf_matrix,
    hypergeom_sf,
    hypergeom_support,
    hypergeom_upper_tail,
    hypergeom_upper_tail_exact,
    validate_hypergeom_params,
)


class TestHypergeomExactEnumeration(unittest.TestCase):
    """Verify PMF/CDF/SF/upper-tail against brute-force subset enumeration."""

    def test_small_population_enumeration_matches_pmf_cdf_sf(self) -> None:
        for N in (5, 8):
            for K in range(N + 1):
                for n in range(N + 1):
                    # Enumerate all C(N, n) subsets of {0, ..., N-1}; items < K are marked.
                    subsets = list(itertools.combinations(range(N), n))
                    total = len(subsets)
                    counts = [sum(1 for item in subset if item < K) for subset in subsets]

                    for k in range(-2, n + 3):
                        exact_pmf = sum(1 for c in counts if c == k) / total
                        exact_cdf = sum(1 for c in counts if c <= k) / total
                        exact_sf = sum(1 for c in counts if c > k) / total
                        exact_upper = sum(1 for c in counts if c >= k) / total

                        self.assertAlmostEqual(
                            hypergeom_pmf(k, N, K, n), exact_pmf, places=12
                        )
                        self.assertAlmostEqual(
                            hypergeom_cdf(k, N, K, n), exact_cdf, places=12
                        )
                        self.assertAlmostEqual(
                            hypergeom_sf(k, N, K, n), exact_sf, places=12
                        )
                        self.assertAlmostEqual(
                            hypergeom_upper_tail(k, N, K, n), exact_upper, places=12
                        )
                        self.assertEqual(
                            hypergeom_cdf_exact(k, N, K, n),
                            Fraction(sum(1 for c in counts if c <= k), total),
                        )
                        self.assertEqual(
                            hypergeom_upper_tail_exact(k, N, K, n),
                            Fraction(sum(1 for c in counts if c >= k), total),
                        )

    def test_exact_combinatorial_precision_in_extreme_tails(self) -> None:
        N, K, n = 400, 20, 100
        denom = math.comb(N, n)
        for k in (0, 1, 5, 10, 15, 18, 19, 20):
            exact_pmf = math.comb(K, k) * math.comb(N - K, n - k) / denom
            exact_cdf = (
                sum(math.comb(K, j) * math.comb(N - K, n - j) for j in range(0, k + 1)) / denom
            )
            exact_sf = (
                sum(math.comb(K, j) * math.comb(N - K, n - j) for j in range(k + 1, K + 1))
                / denom
            )
            exact_upper = (
                sum(math.comb(K, j) * math.comb(N - K, n - j) for j in range(k, K + 1)) / denom
            )

            got_pmf = hypergeom_pmf(k, N, K, n)
            got_cdf = hypergeom_cdf(k, N, K, n)
            got_sf = hypergeom_sf(k, N, K, n)
            got_upper = hypergeom_upper_tail(k, N, K, n)

            self.assertLessEqual(abs(got_pmf - exact_pmf), 1e-14)
            self.assertLessEqual(abs(got_cdf - exact_cdf), 1e-14)
            self.assertLessEqual(abs(got_sf - exact_sf), 1e-14)
            self.assertLessEqual(abs(got_upper - exact_upper), 1e-14)
            if exact_upper > 0.0:
                self.assertLessEqual(abs(got_upper - exact_upper) / exact_upper, 1e-12)

            exact_cdf_frac = Fraction(
                sum(math.comb(K, j) * math.comb(N - K, n - j) for j in range(0, k + 1)), denom
            )
            exact_upper_frac = Fraction(
                sum(math.comb(K, j) * math.comb(N - K, n - j) for j in range(k, K + 1)), denom
            )
            self.assertEqual(hypergeom_cdf_exact(k, N, K, n), exact_cdf_frac)
            self.assertEqual(hypergeom_upper_tail_exact(k, N, K, n), exact_upper_frac)


class TestHypergeomBoundaries(unittest.TestCase):
    """Verify degenerate boundary cases and out-of-support behavior."""

    def test_boundary_K_zero(self) -> None:
        N, K, n = 400, 0, 100
        self.assertEqual(hypergeom_support(N, K, n), (0, 0))
        self.assertEqual(hypergeom_pmf(-1, N, K, n), 0.0)
        self.assertEqual(hypergeom_pmf(0, N, K, n), 1.0)
        self.assertEqual(hypergeom_pmf(1, N, K, n), 0.0)
        self.assertEqual(hypergeom_cdf(-1, N, K, n), 0.0)
        self.assertEqual(hypergeom_cdf(0, N, K, n), 1.0)
        self.assertEqual(hypergeom_cdf(50, N, K, n), 1.0)
        self.assertEqual(hypergeom_sf(-1, N, K, n), 1.0)
        self.assertEqual(hypergeom_sf(0, N, K, n), 0.0)
        self.assertEqual(hypergeom_upper_tail(0, N, K, n), 1.0)
        self.assertEqual(hypergeom_upper_tail(1, N, K, n), 0.0)

    def test_boundary_K_equals_N(self) -> None:
        N, K, n = 400, 400, 100
        self.assertEqual(hypergeom_support(N, K, n), (100, 100))
        self.assertEqual(hypergeom_pmf(99, N, K, n), 0.0)
        self.assertEqual(hypergeom_pmf(100, N, K, n), 1.0)
        self.assertEqual(hypergeom_pmf(101, N, K, n), 0.0)
        self.assertEqual(hypergeom_cdf(99, N, K, n), 0.0)
        self.assertEqual(hypergeom_cdf(100, N, K, n), 1.0)
        self.assertEqual(hypergeom_sf(99, N, K, n), 1.0)
        self.assertEqual(hypergeom_sf(100, N, K, n), 0.0)
        self.assertEqual(hypergeom_upper_tail(100, N, K, n), 1.0)
        self.assertEqual(hypergeom_upper_tail(101, N, K, n), 0.0)

    def test_boundary_n_equals_N(self) -> None:
        N, K, n = 400, 21, 400
        self.assertEqual(hypergeom_support(N, K, n), (21, 21))
        self.assertEqual(hypergeom_pmf(20, N, K, n), 0.0)
        self.assertEqual(hypergeom_pmf(21, N, K, n), 1.0)
        self.assertEqual(hypergeom_pmf(22, N, K, n), 0.0)
        self.assertEqual(hypergeom_cdf(20, N, K, n), 0.0)
        self.assertEqual(hypergeom_cdf(21, N, K, n), 1.0)
        self.assertEqual(hypergeom_sf(20, N, K, n), 1.0)
        self.assertEqual(hypergeom_sf(21, N, K, n), 0.0)
        self.assertEqual(hypergeom_upper_tail(21, N, K, n), 1.0)
        self.assertEqual(hypergeom_upper_tail(22, N, K, n), 0.0)

    def test_boundary_n_zero_and_N_zero(self) -> None:
        for N, K, n in ((10, 5, 0), (10, 0, 0), (0, 0, 0)):
            self.assertEqual(hypergeom_support(N, K, n), (0, 0))
            self.assertEqual(hypergeom_pmf(0, N, K, n), 1.0)
            self.assertEqual(hypergeom_pmf(1, N, K, n), 0.0)
            self.assertEqual(hypergeom_cdf(-1, N, K, n), 0.0)
            self.assertEqual(hypergeom_cdf(0, N, K, n), 1.0)
            self.assertEqual(hypergeom_sf(-1, N, K, n), 1.0)
            self.assertEqual(hypergeom_sf(0, N, K, n), 0.0)

    def test_out_of_support_k_nondegenerate(self) -> None:
        # N=10, K=8, n=5 -> support is [3, 5]
        N, K, n = 10, 8, 5
        self.assertEqual(hypergeom_support(N, K, n), (3, 5))
        for k_low in (-5, 0, 2):
            self.assertEqual(hypergeom_pmf(k_low, N, K, n), 0.0)
            self.assertEqual(hypergeom_cdf(k_low, N, K, n), 0.0)
            self.assertEqual(hypergeom_sf(k_low, N, K, n), 1.0)
            self.assertEqual(hypergeom_upper_tail(k_low, N, K, n), 1.0)
        for k_high in (6, 10, 100):
            self.assertEqual(hypergeom_pmf(k_high, N, K, n), 0.0)
            self.assertEqual(hypergeom_cdf(k_high, N, K, n), 1.0)
            self.assertEqual(hypergeom_sf(k_high, N, K, n), 0.0)
            self.assertEqual(hypergeom_upper_tail(k_high, N, K, n), 0.0)

    def test_vectorized_pmf_array_and_matrix_match_scalar(self) -> None:
        N, n = 20, 7
        k_values = [0, 1, 5, 13, 19, 20]
        mat = hypergeom_pmf_matrix(N, k_values, n)
        self.assertEqual(mat.shape, (len(k_values), n + 1))

        for row_idx, K in enumerate(k_values):
            k_min, vec = hypergeom_pmf_array(N, K, n)
            self.assertAlmostEqual(float(np.sum(vec)), 1.0, places=14)
            self.assertAlmostEqual(float(np.sum(mat[row_idx])), 1.0, places=14)
            for k in range(n + 1):
                expected = hypergeom_pmf(k, N, K, n)
                self.assertAlmostEqual(float(mat[row_idx, k]), expected, places=14)
                if k_min <= k < k_min + vec.size:
                    self.assertAlmostEqual(float(vec[k - k_min]), expected, places=14)

        empty = hypergeom_pmf_matrix(N, [], n)
        self.assertEqual(empty.shape, (0, n + 1))

    def test_invalid_params_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_hypergeom_params(-1, 0, 0)
        with self.assertRaises(ValueError):
            validate_hypergeom_params(10, -1, 5)
        with self.assertRaises(ValueError):
            validate_hypergeom_params(10, 11, 5)
        with self.assertRaises(ValueError):
            validate_hypergeom_params(10, 5, -1)
        with self.assertRaises(ValueError):
            validate_hypergeom_params(10, 5, 11)
        with self.assertRaises(TypeError):
            hypergeom_cdf(True, 10, 5, 5)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            hypergeom_pmf(1.5, 10, 5, 5)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
