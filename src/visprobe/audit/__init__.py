"""Budget enforcement, frozen-population replay, and live audit execution."""

from __future__ import annotations

from visprobe.audit.budget import BudgetExceededError, BudgetGuard
from visprobe.audit.live import (
    DEFAULT_MIN_VALID_PARSE_RATE,
    INVALID_SCORING_POLICY,
    INVALID_SCORING_POLICY_NOTE,
    run_live_audit,
)
from visprobe.audit.replay import (
    REPLAY_SCOPE_NOTE,
    FrozenRecord,
    compute_paired_metrics,
    load_frozen,
    multi_seed_replay,
    replay_audit,
)
from visprobe.audit.session import (
    SHARED_PERMUTATION_RATIONALE,
    AuditSession,
    FrozenRecordSource,
    GuardrailViolationError,
)

__all__ = [
    "AuditSession",
    "BudgetExceededError",
    "BudgetGuard",
    "DEFAULT_MIN_VALID_PARSE_RATE",
    "FrozenRecord",
    "FrozenRecordSource",
    "GuardrailViolationError",
    "INVALID_SCORING_POLICY",
    "INVALID_SCORING_POLICY_NOTE",
    "REPLAY_SCOPE_NOTE",
    "SHARED_PERMUTATION_RATIONALE",
    "compute_paired_metrics",
    "load_frozen",
    "multi_seed_replay",
    "replay_audit",
    "run_live_audit",
]
