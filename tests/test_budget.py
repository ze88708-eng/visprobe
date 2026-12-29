"""Unit tests for visprobe.audit.budget."""

from __future__ import annotations

import unittest

from visprobe.audit.budget import BudgetExceededError, BudgetGuard


class TestBudgetGuard(unittest.TestCase):
    """Verify hard API call ceiling, atomic refusal, and free cache-hit semantics."""

    def test_try_spend_tracks_used_remaining_and_refuses_overspend_atomically(self) -> None:
        guard = BudgetGuard(limit=5)
        self.assertEqual(guard.limit, 5)
        self.assertEqual(guard.used, 0)
        self.assertEqual(guard.remaining, 5)
        self.assertEqual(guard.cache_hits, 0)
        self.assertFalse(guard.is_exhausted)

        self.assertTrue(guard.try_spend(2))
        self.assertEqual(guard.used, 2)
        self.assertEqual(guard.remaining, 3)

        # Overspend attempt must return False and leave used/remaining untouched.
        self.assertFalse(guard.can_spend(4))
        self.assertFalse(guard.try_spend(4))
        self.assertEqual(guard.used, 2)
        self.assertEqual(guard.remaining, 3)

        # Zero spend is a safe no-op.
        self.assertTrue(guard.try_spend(0))
        self.assertEqual(guard.used, 2)

        # Exact remaining spend succeeds and exhausts budget.
        self.assertTrue(guard.try_spend(3))
        self.assertEqual(guard.used, 5)
        self.assertEqual(guard.remaining, 0)
        self.assertTrue(guard.is_exhausted)
        self.assertFalse(guard.try_spend(1))

    def test_spend_raises_on_overspend(self) -> None:
        guard = BudgetGuard(limit=3)
        guard.spend(2)
        with self.assertRaises(BudgetExceededError):
            guard.spend(2)
        self.assertEqual(guard.used, 2)
        self.assertEqual(guard.remaining, 1)

    def test_cache_hits_never_consume_api_budget(self) -> None:
        guard = BudgetGuard(limit=2)
        guard.record_cache_hit(10)
        self.assertEqual(guard.cache_hits, 10)
        self.assertEqual(guard.used, 0)
        self.assertEqual(guard.remaining, 2)
        self.assertFalse(guard.is_exhausted)

        guard.spend(2)
        guard.record_cache_hit(5)
        self.assertEqual(guard.used, 2)
        self.assertEqual(guard.remaining, 0)
        self.assertEqual(guard.cache_hits, 15)
        self.assertEqual(
            guard.snapshot(),
            {"limit": 2, "used": 2, "remaining": 0, "cache_hits": 15},
        )

    def test_validation_rejects_negative_and_bool(self) -> None:
        with self.assertRaises(ValueError):
            BudgetGuard(limit=-1)
        with self.assertRaises(TypeError):
            BudgetGuard(limit=True)  # type: ignore[arg-type]

        guard = BudgetGuard(limit=5)
        with self.assertRaises(ValueError):
            guard.try_spend(-1)
        with self.assertRaises(TypeError):
            guard.try_spend(False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            guard.record_cache_hit(-2)


if __name__ == "__main__":
    unittest.main()
