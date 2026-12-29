"""Hard API call budget guard for VisProbe audits.

Billing semantics:
    - :class:`BudgetGuard` enforces an absolute ceiling (``limit``) on
      **uncached, live VLM API calls** only.
    - **Cache hits do NOT consume budget.** When an evaluation query is served
      from :class:`~visprobe.clients.cache.SQLiteCache`, callers must **not**
      call :meth:`BudgetGuard.try_spend` or :meth:`BudgetGuard.spend`; instead,
      they may call :meth:`BudgetGuard.record_cache_hit` for transparent
      accounting.
    - Callers must invoke :meth:`try_spend` (or :meth:`spend`) **before**
      sending any live VLM request. Requests that would exceed ``limit`` are
      rejected atomically without modifying :attr:`used`.
"""

from __future__ import annotations


class BudgetExceededError(RuntimeError):
    """Raised when an API call spend request would exceed the configured budget."""


def _require_non_negative_int(name: str, value: int) -> int:
    """Validate that ``value`` is a non-negative built-in integer (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}.")
    return value


class BudgetGuard:
    """Deterministic hard guard limiting total uncached VLM API calls.

    Cache hits are tracked separately via :meth:`record_cache_hit` and never
    deduct from :attr:`remaining`.
    """

    def __init__(self, limit: int) -> None:
        """Initialize the budget guard with a fixed call ceiling.

        Args:
            limit: Maximum number of uncached VLM API calls permitted (``>= 0``).

        Raises:
            TypeError: If ``limit`` is not an ``int`` (or is a ``bool``).
            ValueError: If ``limit < 0``.
        """
        self._limit: int = _require_non_negative_int("limit", limit)
        self._used: int = 0
        self._cache_hits: int = 0

    @property
    def limit(self) -> int:
        """Total allowed uncached API calls."""
        return self._limit

    @property
    def used(self) -> int:
        """Number of uncached API calls consumed so far."""
        return self._used

    @property
    def remaining(self) -> int:
        """Remaining uncached API calls available (``limit - used``)."""
        return self._limit - self._used

    @property
    def cache_hits(self) -> int:
        """Number of cache hits recorded (never charged against :attr:`limit`)."""
        return self._cache_hits

    @property
    def is_exhausted(self) -> bool:
        """Return ``True`` when no remaining API call budget is left."""
        return self._used >= self._limit

    def can_spend(self, n: int = 1) -> bool:
        """Return whether ``n`` uncached API calls fit within remaining budget.

        Args:
            n: Non-negative number of API calls to check.

        Returns:
            ``True`` iff ``used + n <= limit``.
        """
        amount = _require_non_negative_int("n", n)
        return self._used + amount <= self._limit

    def try_spend(self, n: int = 1) -> bool:
        """Atomically charge ``n`` uncached API calls if within budget.

        If ``used + n > limit``, the request is refused, :attr:`used` is left
        unchanged, and ``False`` is returned. Do **not** call this method on
        cache hits (cache hits are free; use :meth:`record_cache_hit`).

        Args:
            n: Non-negative number of uncached API calls to reserve/charge.

        Returns:
            ``True`` if budget was available and charged; ``False`` if refused.

        Raises:
            TypeError: If ``n`` is not an ``int`` (or is a ``bool``).
            ValueError: If ``n < 0``.
        """
        amount = _require_non_negative_int("n", n)
        if self._used + amount > self._limit:
            return False
        self._used += amount
        return True

    def spend(self, n: int = 1) -> None:
        """Charge ``n`` uncached API calls or raise :class:`BudgetExceededError`.

        Args:
            n: Non-negative number of uncached API calls to reserve/charge.

        Raises:
            BudgetExceededError: If charging ``n`` would exceed :attr:`limit`.
        """
        amount = _require_non_negative_int("n", n)
        if not self.try_spend(amount):
            raise BudgetExceededError(
                f"Cannot spend {amount} API call(s): remaining budget is "
                f"{self.remaining} (used={self._used}, limit={self._limit})."
            )

    def record_cache_hit(self, n: int = 1) -> None:
        """Record ``n`` cache hits without consuming any API call budget.

        Args:
            n: Non-negative number of cache hits served.
        """
        amount = _require_non_negative_int("n", n)
        self._cache_hits += amount

    def snapshot(self) -> dict[str, int]:
        """Return a JSON-serializable accounting snapshot."""
        return {
            "limit": self._limit,
            "used": self._used,
            "remaining": self.remaining,
            "cache_hits": self._cache_hits,
        }
