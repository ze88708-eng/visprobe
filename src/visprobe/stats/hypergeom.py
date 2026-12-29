"""Exact finite-population hypergeometric distribution utilities.

This module wraps SciPy's hypergeometric distribution with explicit handling of
degenerate boundary cases (``K = 0``, ``K = N``, ``n = 0``, ``n = N``,
``N = 0``), out-of-support queries, strict input validation, and vectorized
conditional-transition matrices for dynamic programming.

Parameter convention throughout this module:
    - ``N``: finite population size (``N >= 0``).
    - ``K``: number of marked/regression items in the population (``0 <= K <= N``).
    - ``n``: number of items drawn without replacement (``0 <= n <= N``).
    - ``k``: observed count of marked items in the sample (any integer).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction

import numpy as np
from numpy.typing import NDArray
from scipy.stats import hypergeom as _scipy_hypergeom


def _require_int(name: str, value: int | np.integer) -> int:
    """Validate that ``value`` is an integer (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    return int(value)


def _clamp_probability(value: float) -> float:
    """Clamp a finite probability into ``[0.0, 1.0]``."""
    if not math.isfinite(value):
        raise FloatingPointError(f"Non-finite probability encountered: {value!r}.")
    if value <= 0.0:
        return 0.0
    if value >= 1.0:
        return 1.0
    return value


def validate_hypergeom_params(N: int, K: int, n: int) -> tuple[int, int, int]:
    """Validate hypergeometric parameters ``(N, K, n)``.

    Args:
        N: Population size (``N >= 0``).
        K: Number of marked items in the population (``0 <= K <= N``).
        n: Sample size drawn without replacement (``0 <= n <= N``).

    Returns:
        Validated ``(N, K, n)`` tuple as built-in ``int`` values.

    Raises:
        TypeError: If any parameter is not an integer (or is a ``bool``).
        ValueError: If parameter bounds are violated.
    """
    pop = _require_int("N", N)
    marked = _require_int("K", K)
    draws = _require_int("n", n)

    if pop < 0:
        raise ValueError(f"Population size N must be >= 0, got {pop}.")
    if marked < 0 or marked > pop:
        raise ValueError(f"Population count K must satisfy 0 <= K <= N ({pop}), got {marked}.")
    if draws < 0 or draws > pop:
        raise ValueError(f"Sample size n must satisfy 0 <= n <= N ({pop}), got {draws}.")
    return pop, marked, draws


def hypergeom_support(N: int, K: int, n: int) -> tuple[int, int]:
    """Return the exact integer support ``(k_min, k_max)`` of ``Hypergeom(N, K, n)``.

    Args:
        N: Population size.
        K: Number of marked items in the population.
        n: Sample size drawn without replacement.

    Returns:
        Inclusive support bounds ``(k_min, k_max)`` where
        ``k_min = max(0, n - (N - K))`` and ``k_max = min(n, K)``.
    """
    pop, marked, draws = validate_hypergeom_params(N, K, n)
    k_min = max(0, draws - (pop - marked))
    k_max = min(draws, marked)
    return k_min, k_max


def hypergeom_pmf(k: int, N: int, K: int, n: int) -> float:
    """Compute the exact hypergeometric probability mass ``P(X = k)``.

    Explicitly resolves out-of-support values and degenerate boundary cases
    (``K = 0``, ``K = N``, ``n = 0``, ``n = N``, ``N = 0``) without floating-point
    artifacts.

    Args:
        k: Observed sample count (may lie outside the support).
        N: Population size.
        K: Number of marked items in the population.
        n: Sample size drawn without replacement.

    Returns:
        Exact probability ``P(X = k)`` in ``[0.0, 1.0]``.
    """
    obs = _require_int("k", k)
    pop, marked, draws = validate_hypergeom_params(N, K, n)
    k_min = max(0, draws - (pop - marked))
    k_max = min(draws, marked)

    if obs < k_min or obs > k_max:
        return 0.0
    if k_min == k_max:
        return 1.0
    return _clamp_probability(float(_scipy_hypergeom.pmf(obs, pop, marked, draws)))


def hypergeom_cdf(k: int, N: int, K: int, n: int) -> float:
    """Compute the exact hypergeometric cumulative distribution ``P(X <= k)``.

    Args:
        k: Upper threshold (may lie outside the support).
        N: Population size.
        K: Number of marked items in the population.
        n: Sample size drawn without replacement.

    Returns:
        Exact lower-tail probability ``P(X <= k)`` in ``[0.0, 1.0]``.
    """
    obs = _require_int("k", k)
    pop, marked, draws = validate_hypergeom_params(N, K, n)
    k_min = max(0, draws - (pop - marked))
    k_max = min(draws, marked)

    if obs < k_min:
        return 0.0
    if obs >= k_max:
        return 1.0
    return _clamp_probability(float(_scipy_hypergeom.cdf(obs, pop, marked, draws)))


def hypergeom_sf(k: int, N: int, K: int, n: int) -> float:
    """Compute the exact hypergeometric survival function ``P(X > k)``.

    Follows the standard SciPy survival-function convention ``sf(k) = P(X > k)
    = P(X >= k + 1)``. For inclusive upper-tail tests ``P(X >= k)``, use
    :func:`hypergeom_upper_tail`.

    Args:
        k: Strict lower threshold (may lie outside the support).
        N: Population size.
        K: Number of marked items in the population.
        n: Sample size drawn without replacement.

    Returns:
        Exact strict upper-tail probability ``P(X > k)`` in ``[0.0, 1.0]``.
    """
    obs = _require_int("k", k)
    pop, marked, draws = validate_hypergeom_params(N, K, n)
    k_min = max(0, draws - (pop - marked))
    k_max = min(draws, marked)

    if obs < k_min:
        return 1.0
    if obs >= k_max:
        return 0.0
    return _clamp_probability(float(_scipy_hypergeom.sf(obs, pop, marked, draws)))


def hypergeom_upper_tail(k: int, N: int, K: int, n: int) -> float:
    """Compute the exact inclusive upper-tail probability ``P(X >= k)``.

    Evaluates ``hypergeom_sf(k - 1, N, K, n)`` directly to avoid catastrophic
    cancellation from ``1 - cdf(k - 1)`` in extreme upper tails.

    Args:
        k: Inclusive lower threshold (may lie outside the support).
        N: Population size.
        K: Number of marked items in the population.
        n: Sample size drawn without replacement.

    Returns:
        Exact inclusive upper-tail probability ``P(X >= k)`` in ``[0.0, 1.0]``.
    """
    obs = _require_int("k", k)
    return hypergeom_sf(obs - 1, N, K, n)


def _sum_hypergeom_weights(N: int, K: int, n: int, lo: int, hi: int) -> int:
    """Compute exact integer sum ``sum_{j=lo}^{hi} C(K, j) * C(N - K, n - j)``."""
    if lo > hi:
        return 0
    term = math.comb(K, lo) * math.comb(N - K, n - lo)
    total = term
    for j in range(lo, hi):
        term = (term * (K - j) * (n - j)) // ((j + 1) * (N - K - n + j + 1))
        total += term
    return total


def hypergeom_cdf_exact(k: int, N: int, K: int, n: int) -> Fraction:
    """Compute the exact rational lower-tail probability ``P(X <= k)``.

    Uses exact integer combinatorics and sums over the shorter side of the
    support to avoid floating-point rounding near decision boundaries.

    Args:
        k: Upper threshold (may lie outside the support).
        N: Population size.
        K: Number of marked items in the population.
        n: Sample size drawn without replacement.

    Returns:
        Exact rational probability ``P(X <= k)`` as a :class:`fractions.Fraction`.
    """
    obs = _require_int("k", k)
    pop, marked, draws = validate_hypergeom_params(N, K, n)
    k_min = max(0, draws - (pop - marked))
    k_max = min(draws, marked)

    if obs < k_min:
        return Fraction(0)
    if obs >= k_max:
        return Fraction(1)

    denom = math.comb(pop, draws)
    if (obs - k_min + 1) <= (k_max - obs):
        num = _sum_hypergeom_weights(pop, marked, draws, k_min, obs)
    else:
        comp = _sum_hypergeom_weights(pop, marked, draws, obs + 1, k_max)
        num = denom - comp
    return Fraction(num, denom)


def hypergeom_upper_tail_exact(k: int, N: int, K: int, n: int) -> Fraction:
    """Compute the exact rational inclusive upper-tail probability ``P(X >= k)``.

    Uses exact integer combinatorics and sums over the shorter side of the
    support to avoid floating-point rounding near decision boundaries.

    Args:
        k: Inclusive lower threshold (may lie outside the support).
        N: Population size.
        K: Number of marked items in the population.
        n: Sample size drawn without replacement.

    Returns:
        Exact rational probability ``P(X >= k)`` as a :class:`fractions.Fraction`.
    """
    obs = _require_int("k", k)
    pop, marked, draws = validate_hypergeom_params(N, K, n)
    k_min = max(0, draws - (pop - marked))
    k_max = min(draws, marked)

    if obs <= k_min:
        return Fraction(1)
    if obs > k_max:
        return Fraction(0)

    denom = math.comb(pop, draws)
    if (k_max - obs + 1) <= (obs - k_min):
        num = _sum_hypergeom_weights(pop, marked, draws, obs, k_max)
    else:
        comp = _sum_hypergeom_weights(pop, marked, draws, k_min, obs - 1)
        num = denom - comp
    return Fraction(num, denom)


def hypergeom_pmf_array(N: int, K: int, n: int) -> tuple[int, NDArray[np.float64]]:
    """Compute the exact PMF vector over the full support ``[k_min, k_max]``.

    Args:
        N: Population size.
        K: Number of marked items in the population.
        n: Sample size drawn without replacement.

    Returns:
        Tuple ``(k_min, probs)`` where ``probs[i] == P(X = k_min + i)`` for
        ``0 <= i <= k_max - k_min``.
    """
    pop, marked, draws = validate_hypergeom_params(N, K, n)
    k_min = max(0, draws - (pop - marked))
    k_max = min(draws, marked)

    if k_min == k_max:
        return k_min, np.array([1.0], dtype=np.float64)

    ks = np.arange(k_min, k_max + 1, dtype=np.int64)
    probs = np.asarray(_scipy_hypergeom.pmf(ks, pop, marked, draws), dtype=np.float64)
    np.clip(probs, 0.0, 1.0, out=probs)
    return k_min, probs


def hypergeom_pmf_matrix(
    N: int,
    K_values: Sequence[int] | NDArray[np.integer],
    n: int,
) -> NDArray[np.float64]:
    """Compute a vectorized matrix of hypergeometric PMFs across multiple ``K`` values.

    Each row ``i`` corresponds to ``Hypergeom(N, K_values[i], n)`` evaluated at
    ``k = 0, 1, ..., n``. Degenerate rows (``K = 0``, ``K = N``, ``n = 0``,
    ``n = N``, ``N = 0``) are filled explicitly with exact ``0.0``/``1.0`` entries.

    Args:
        N: Remaining population size (``N >= 0``).
        K_values: One-dimensional sequence or integer array of ``K`` counts,
            each satisfying ``0 <= K <= N``.
        n: Sample size drawn without replacement (``0 <= n <= N``).

    Returns:
        Float64 array of shape ``(len(K_values), n + 1)``.

    Raises:
        TypeError: If ``N``, ``n``, or any element of ``K_values`` is not an integer.
        ValueError: If parameter bounds are violated or ``K_values`` is not 1D.
    """
    pop = _require_int("N", N)
    draws = _require_int("n", n)
    if pop < 0:
        raise ValueError(f"Population size N must be >= 0, got {pop}.")
    if draws < 0 or draws > pop:
        raise ValueError(f"Sample size n must satisfy 0 <= n <= N ({pop}), got {draws}.")

    if isinstance(K_values, np.ndarray):
        if K_values.ndim != 1:
            raise ValueError(f"K_values must be 1D, got shape {K_values.shape}.")
        if not np.issubdtype(K_values.dtype, np.integer):
            raise TypeError(f"K_values must have an integer dtype, got {K_values.dtype}.")
        k_arr = K_values.astype(np.int64, copy=False)
    else:
        k_arr = np.array([_require_int("K_values element", val) for val in K_values], dtype=np.int64)

    if k_arr.size > 0 and (int(np.min(k_arr)) < 0 or int(np.max(k_arr)) > pop):
        raise ValueError(f"All K_values must satisfy 0 <= K <= N ({pop}).")

    result = np.zeros((k_arr.size, draws + 1), dtype=np.float64)
    if k_arr.size == 0:
        return result

    k_mins = np.maximum(0, draws - (pop - k_arr))
    k_maxs = np.minimum(draws, k_arr)
    deg_mask = k_mins == k_maxs

    if np.any(deg_mask):
        result[deg_mask, k_mins[deg_mask]] = 1.0

    nondeg_mask = ~deg_mask
    if np.any(nondeg_mask):
        ks = np.arange(draws + 1, dtype=np.int64)[None, :]
        k_sub = k_arr[nondeg_mask][:, None]
        raw = np.asarray(_scipy_hypergeom.pmf(ks, pop, k_sub, draws), dtype=np.float64)
        support_mask = (ks >= k_mins[nondeg_mask][:, None]) & (ks <= k_maxs[nondeg_mask][:, None])
        result[nondeg_mask] = np.where(support_mask, np.clip(raw, 0.0, 1.0), 0.0)

    return result
