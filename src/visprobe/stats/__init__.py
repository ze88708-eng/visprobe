"""Exact finite-population statistical engine for VisProbe."""

from __future__ import annotations

from visprobe.stats.hypergeom import (
    hypergeom_cdf,
    hypergeom_pmf,
    hypergeom_pmf_array,
    hypergeom_pmf_matrix,
    hypergeom_sf,
    hypergeom_support,
    hypergeom_upper_tail,
    validate_hypergeom_params,
)
from visprobe.stats.operating import (
    OperatingPoint,
    OperatingSweep,
    compute_operating_point,
    scan_operating_characteristics,
)
from visprobe.stats.sequential import (
    AlphaBudgetExceededError,
    AlphaSpendRecord,
    AuditConfig,
    CheckpointResult,
    Decision,
    TierAlphaLedger,
    compute_k_accept_max,
    evaluate_checkpoint,
    evaluate_checkpoint_with_ledger,
)

__all__ = [
    "AlphaBudgetExceededError",
    "AlphaSpendRecord",
    "AuditConfig",
    "CheckpointResult",
    "Decision",
    "OperatingPoint",
    "OperatingSweep",
    "TierAlphaLedger",
    "compute_k_accept_max",
    "compute_operating_point",
    "evaluate_checkpoint",
    "evaluate_checkpoint_with_ledger",
    "hypergeom_cdf",
    "hypergeom_pmf",
    "hypergeom_pmf_array",
    "hypergeom_pmf_matrix",
    "hypergeom_sf",
    "hypergeom_support",
    "hypergeom_upper_tail",
    "scan_operating_characteristics",
    "validate_hypergeom_params",
]
