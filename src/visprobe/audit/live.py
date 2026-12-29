"""Deterministic single-tier live audit runner with cache and budget guard.

Executes a pre-specified sequential audit against a :class:`VLMClient` backed
by :class:`SQLiteCache` and :class:`BudgetGuard`. Every actual HTTP attempt
(including retries) is guarded by :class:`BudgetGuard`; cache hits remain free.
Unparseable responses (``parsed is None``) are explicitly tracked as invalid
and never silently dropped, while a pre-specified data quality gate prevents
emitting a publishable ``PASS`` when valid response quality is insufficient.
"""

from __future__ import annotations

import inspect
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from visprobe.audit.budget import BudgetExceededError, BudgetGuard
from visprobe.audit.replay import (
    STOPPING_BIAS_NOTE,
    FrozenRecord,
    _config_to_dict,
    compute_paired_metrics,
)
from visprobe.clients.cache import CacheKey, SQLiteCache, contains_sensitive_text
from visprobe.clients.vlm import (
    ENV_API_KEY,
    VLMClient,
    prompt_sha256,
)
from visprobe.datasets.pope import EvalItem
from visprobe.stats.sequential import AuditConfig, Decision, evaluate_checkpoint
from visprobe.vision.degradation import (
    DEFAULT_STANDARD_SIZE,
    PREPROCESS_VERSION,
    degrade,
    encode_image_png,
    image_sha256,
    parse_tier_size,
    resize_long_edge,
)

DEFAULT_MIN_VALID_PARSE_RATE: float = 0.90

INVALID_SCORING_POLICY: str = "invalid_as_incorrect"
INVALID_SCORING_POLICY_NOTE: str = (
    "Unparseable responses (parsed=None) are retained in the sample without "
    "resampling or dropping and scored as incorrect (a_correct=False or "
    "b_correct=False). Because paired invalid responses map to (A=0, B=0) "
    "and produce zero observed regressions, a pre-specified data quality gate "
    "blocks PASS and returns INCONCLUSIVE when valid response quality is "
    "insufficient."
)


@dataclass
class _QueryAccounting:
    """Per-run breakdown of logical queries, HTTP attempts, and cache hits."""

    logical_queries: int = 0
    completed_logical_queries: int = 0
    aborted_logical_queries: int = 0
    http_attempts: int = 0
    cache_hits: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "logical_queries": self.logical_queries,
            "completed_logical_queries": self.completed_logical_queries,
            "aborted_logical_queries": self.aborted_logical_queries,
            "http_attempts": self.http_attempts,
            "cache_hits": self.cache_hits,
        }


def _resolve_image_path(image_path: str, base_dir: Path | None) -> Path:
    """Resolve an item image path, anchoring relative paths to ``base_dir``."""
    path = Path(image_path)
    if path.is_absolute() or base_dir is None:
        return path
    return base_dir / path


def _extract_client_identity(
    client: VLMClient,
) -> tuple[str, str, str, Mapping[str, Any]]:
    """Extract and strictly validate required :class:`VLMClient` identity metadata.

    Never falls back to placeholder values such as ``"unknown-model"``.
    """
    required_attrs = (
        "deployment_id",
        "model_id",
        "system_prompt",
        "decoding_params",
        "answer_yes_no",
    )
    missing = [attr for attr in required_attrs if not hasattr(client, attr)]
    if missing:
        raise TypeError(
            "VLM client does not implement required VLMClient protocol "
            f"attribute(s): {', '.join(missing)}."
        )
    if not callable(client.answer_yes_no):
        raise TypeError("VLM client attribute 'answer_yes_no' must be callable.")

    deployment_id = client.deployment_id
    if not isinstance(deployment_id, str):
        raise TypeError(
            f"client.deployment_id must be a str, got {type(deployment_id).__name__}."
        )
    if not deployment_id.strip():
        raise ValueError("client.deployment_id must be a non-empty string.")

    model_id = client.model_id
    if not isinstance(model_id, str):
        raise TypeError(f"client.model_id must be a str, got {type(model_id).__name__}.")
    if not model_id.strip():
        raise ValueError("client.model_id must be a non-empty string.")

    system_prompt = client.system_prompt
    if not isinstance(system_prompt, str):
        raise TypeError(
            f"client.system_prompt must be a str, got {type(system_prompt).__name__}."
        )

    decoding_params = client.decoding_params
    if not isinstance(decoding_params, Mapping):
        raise TypeError(
            f"client.decoding_params must be a Mapping, got {type(decoding_params).__name__}."
        )

    return deployment_id, model_id, system_prompt, decoding_params


def _client_supports_budget_arg(client: VLMClient) -> bool:
    """Return ``True`` if ``client.answer_yes_no`` accepts a ``budget`` parameter."""
    try:
        sig = inspect.signature(client.answer_yes_no)
    except (TypeError, ValueError):
        return False
    return "budget" in sig.parameters


def _evaluate_data_quality_gate(
    *,
    n_evaluated: int,
    invalid_a: int,
    invalid_b: int,
    min_valid_parse_rate: float,
) -> tuple[bool, str | None, dict[str, Any]]:
    """Evaluate the pre-specified response quality condition for PASS eligibility."""
    total_responses = 2 * n_evaluated
    if n_evaluated == 0:
        return (
            False,
            "No complete pairs were evaluated.",
            {
                "valid_a": 0,
                "valid_b": 0,
                "valid_parse_rate": None,
                "valid_rate_a": None,
                "valid_rate_b": None,
            },
        )

    valid_a = n_evaluated - invalid_a
    valid_b = n_evaluated - invalid_b
    valid_total = valid_a + valid_b
    valid_parse_rate = valid_total / total_responses
    valid_rate_a = valid_a / n_evaluated
    valid_rate_b = valid_b / n_evaluated

    metrics = {
        "valid_a": valid_a,
        "valid_b": valid_b,
        "valid_parse_rate": valid_parse_rate,
        "valid_rate_a": valid_rate_a,
        "valid_rate_b": valid_rate_b,
    }

    if valid_total == 0:
        return (
            False,
            (
                f"Zero valid responses received (0/{total_responses} parsed); "
                "PASS is blocked by the pre-specified data quality gate and "
                "downgraded to INCONCLUSIVE."
            ),
            metrics,
        )

    if valid_a == 0 or valid_b == 0:
        return (
            False,
            (
                f"At least one arm produced zero valid responses "
                f"(valid_a={valid_a}/{n_evaluated}, valid_b={valid_b}/{n_evaluated}); "
                "PASS is blocked by the pre-specified data quality gate and "
                "downgraded to INCONCLUSIVE."
            ),
            metrics,
        )

    if (
        valid_parse_rate < min_valid_parse_rate
        or valid_rate_a < min_valid_parse_rate
        or valid_rate_b < min_valid_parse_rate
    ):
        return (
            False,
            (
                f"Valid parse rate below pre-specified minimum {min_valid_parse_rate:.4f} "
                f"(overall={valid_parse_rate:.4f}, A={valid_rate_a:.4f}, B={valid_rate_b:.4f}); "
                "PASS is blocked by the pre-specified data quality gate and "
                "downgraded to INCONCLUSIVE."
            ),
            metrics,
        )

    return True, None, metrics


def _query_cached(
    *,
    client: VLMClient,
    supports_budget_arg: bool,
    cache: SQLiteCache,
    budget: BudgetGuard,
    accounting: _QueryAccounting,
    image_bytes: bytes,
    question: str,
    deployment_id: str,
    model_id: str,
    decoding_params: Mapping[str, Any],
    system_prompt: str,
    preprocess_version: str,
) -> tuple[bool, bool | None]:
    """Query a VLM with cache-first lookup and per-attempt hard budget enforcement.

    Returns:
        Tuple ``(completed, parsed)`` where ``completed`` is ``False`` iff the
        call (or an internal retry) was blocked by :class:`BudgetGuard` on a
        cache miss.
    """
    key = CacheKey(
        deployment_id=deployment_id,
        image_hash=image_sha256(image_bytes),
        model_id=model_id,
        prompt_hash=prompt_sha256(question, system_prompt=system_prompt),
        decoding_params=decoding_params,
        preprocess_version=preprocess_version,
    )
    cached = cache.get(key)
    if cached is not None:
        budget.record_cache_hit(1)
        accounting.cache_hits += 1
        accounting.logical_queries += 1
        accounting.completed_logical_queries += 1
        return True, cached.parsed

    if not budget.can_spend(1):
        return False, None

    used_before = budget.used
    if supports_budget_arg:
        try:
            answer = client.answer_yes_no(image_bytes, question, budget=budget)  # type: ignore[call-arg]
        except BudgetExceededError:
            attempts_made = budget.used - used_before
            accounting.http_attempts += attempts_made
            if attempts_made > 0:
                accounting.logical_queries += 1
                accounting.aborted_logical_queries += 1
            return False, None
        attempts_made = budget.used - used_before
        if attempts_made == 0:
            if not budget.try_spend(1):
                return False, None
            attempts_made = 1
        accounting.http_attempts += attempts_made
    else:
        if not budget.try_spend(1):
            return False, None
        accounting.http_attempts += 1
        answer = client.answer_yes_no(image_bytes, question)

    accounting.logical_queries += 1
    accounting.completed_logical_queries += 1

    env_key = os.environ.get(ENV_API_KEY, "").strip()
    extra_secrets = (env_key,) if env_key else ()
    if not contains_sensitive_text(answer.text, extra_secrets=extra_secrets):
        cache.put(key, raw_text=answer.text, parsed=answer.parsed)

    return True, answer.parsed


def run_live_audit(
    items: Sequence[EvalItem],
    tier: str,
    config: AuditConfig,
    *,
    client: VLMClient,
    cache: SQLiteCache,
    budget: BudgetGuard,
    seed: int = 0,
    standard_size: int = DEFAULT_STANDARD_SIZE,
    image_base_dir: Path | None = None,
    preprocess_version: str = PREPROCESS_VERSION,
    min_valid_parse_rate: float = DEFAULT_MIN_VALID_PARSE_RATE,
) -> dict[str, Any]:
    """Run a single-tier budgeted sequential audit over real or mocked VLM queries.

    Args:
        items: Validated evaluation items whose length equals ``config.population_size``.
        tier: Degradation tier identifier (e.g., ``"128px"`` or ``"96px"``).
        config: Validated :class:`AuditConfig`.
        client: VLM client conforming to :class:`VLMClient`.
        cache: :class:`SQLiteCache` used for deterministic response reuse.
        budget: :class:`BudgetGuard` enforcing the hard uncached HTTP attempt limit.
        seed: Deterministic permutation seed for without-replacement sampling.
        standard_size: Standard long-edge pixel size (default ``512``).
        image_base_dir: Optional base directory (e.g., the manifest's parent
            directory) used to resolve relative ``EvalItem.image_path`` entries.
        preprocess_version: Preprocessing version tag included in cache keys.
        min_valid_parse_rate: Pre-specified minimum valid Yes/No parse rate in
            ``(0.0, 1.0]`` required (overall and per arm) to allow emitting
            ``PASS`` (default ``0.90``).

    Returns:
        Structured JSON-serializable audit report dictionary. Never contains
        API keys or credentials.

    Raises:
        TypeError: If arguments or ``client`` do not conform to required types/protocol.
        ValueError: If ``len(items) != config.population_size``, ``tier`` is
            invalid, or ``min_valid_parse_rate`` is out of bounds.
        FileNotFoundError: If a sampled image file cannot be found.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}.")
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}.")
    if isinstance(min_valid_parse_rate, bool) or not isinstance(
        min_valid_parse_rate, (int, float)
    ):
        raise TypeError(
            f"min_valid_parse_rate must be numeric, got {type(min_valid_parse_rate).__name__}."
        )
    min_valid_rate = float(min_valid_parse_rate)
    if not math.isfinite(min_valid_rate) or min_valid_rate <= 0.0 or min_valid_rate > 1.0:
        raise ValueError(
            f"min_valid_parse_rate must be finite and in (0.0, 1.0], got {min_valid_parse_rate}."
        )
    if len(items) != config.population_size:
        raise ValueError(
            f"Manifest contains {len(items)} item(s), which does not match "
            f"config.population_size ({config.population_size})."
        )

    tier_size = parse_tier_size(tier)
    if tier_size > standard_size:
        raise ValueError(
            f"Tier size ({tier_size}) must be <= standard_size ({standard_size})."
        )

    deployment_id, model_id, system_prompt, decoding_params = _extract_client_identity(
        client
    )
    # Validate cache key metadata up front before reading images or spending budget.
    CacheKey(
        deployment_id=deployment_id,
        image_hash="0" * 64,
        model_id=model_id,
        prompt_hash=prompt_sha256("validation", system_prompt=system_prompt),
        decoding_params=decoding_params,
        preprocess_version=preprocess_version,
    )
    supports_budget_arg = _client_supports_budget_arg(client)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(items))
    ordered = [items[int(i)] for i in perm]

    evaluated_records: list[FrozenRecord] = []
    trajectory: list[dict[str, Any]] = []
    accounting = _QueryAccounting()
    invalid_a = 0
    invalid_b = 0
    final_decision: Decision = Decision.INCONCLUSIVE
    statistical_decision: Decision | None = None
    stopped_reason: str = "final_checkpoint"
    budget_exhausted: bool = False
    blocked_pass: bool = False
    stopped_cp_idx: int | None = None

    next_item_idx = 0
    for cp_idx, target_n in enumerate(config.checkpoints):
        while next_item_idx < target_n:
            item = ordered[next_item_idx]
            img_path = _resolve_image_path(item.image_path, image_base_dir)
            with Image.open(img_path) as raw_img:
                img_a = resize_long_edge(raw_img, standard_size)
                img_b = degrade(raw_img, tier_size, standard_size=standard_size)

            bytes_a = encode_image_png(img_a)
            bytes_b = encode_image_png(img_b)

            ok_a, parsed_a = _query_cached(
                client=client,
                supports_budget_arg=supports_budget_arg,
                cache=cache,
                budget=budget,
                accounting=accounting,
                image_bytes=bytes_a,
                question=item.question,
                deployment_id=deployment_id,
                model_id=model_id,
                decoding_params=decoding_params,
                system_prompt=system_prompt,
                preprocess_version=preprocess_version,
            )
            if not ok_a:
                budget_exhausted = True
                break

            ok_b, parsed_b = _query_cached(
                client=client,
                supports_budget_arg=supports_budget_arg,
                cache=cache,
                budget=budget,
                accounting=accounting,
                image_bytes=bytes_b,
                question=item.question,
                deployment_id=deployment_id,
                model_id=model_id,
                decoding_params=decoding_params,
                system_prompt=system_prompt,
                preprocess_version=preprocess_version,
            )
            if not ok_b:
                budget_exhausted = True
                break

            if parsed_a is None:
                invalid_a += 1
            if parsed_b is None:
                invalid_b += 1

            a_correct = parsed_a is not None and parsed_a == item.label
            b_correct = parsed_b is not None and parsed_b == item.label
            evaluated_records.append(
                FrozenRecord(
                    item_id=item.item_id,
                    tier=tier,
                    a_correct=a_correct,
                    b_correct=b_correct,
                )
            )
            next_item_idx += 1

        if budget_exhausted:
            final_decision = Decision.INCONCLUSIVE
            stopped_reason = "budget_exhausted"
            break

        k_curr = sum(1 for rec in evaluated_records if rec.is_regression)
        res = evaluate_checkpoint(config, n=target_n, k=k_curr, checkpoint_index=cp_idx)
        cp_entry: dict[str, Any] = {
            "checkpoint_index": res.checkpoint_index,
            "n": res.n,
            "k": res.k,
            "sample_regression_rate": res.k / res.n,
            "p_value_pass": res.p_value_pass,
            "p_value_fail": res.p_value_fail,
            "alpha_used": res.alpha_used,
            "alpha_threshold": res.alpha_threshold,
            "cumulative_alpha_used": res.cumulative_alpha_used,
            "decision": str(res.decision),
            "is_final_checkpoint": res.is_final_checkpoint,
        }
        trajectory.append(cp_entry)
        if res.decision is not Decision.CONTINUE:
            statistical_decision = res.decision
            stopped_cp_idx = cp_idx
            if res.decision is Decision.PASS:
                gate_ok, _, _ = _evaluate_data_quality_gate(
                    n_evaluated=len(evaluated_records),
                    invalid_a=invalid_a,
                    invalid_b=invalid_b,
                    min_valid_parse_rate=min_valid_rate,
                )
                if not gate_ok:
                    final_decision = Decision.INCONCLUSIVE
                    stopped_reason = "data_quality_gate_failed"
                    blocked_pass = True
                    cp_entry["data_quality_override"] = str(Decision.INCONCLUSIVE)
                    break
            final_decision = res.decision
            stopped_reason = (
                "early_stop" if not res.is_final_checkpoint else "final_checkpoint"
            )
            break

    n_evaluated = len(evaluated_records)
    total_responses = 2 * n_evaluated
    invalid_total = invalid_a + invalid_b
    quality_passed, quality_reason, quality_metrics = _evaluate_data_quality_gate(
        n_evaluated=n_evaluated,
        invalid_a=invalid_a,
        invalid_b=invalid_b,
        min_valid_parse_rate=min_valid_rate,
    )

    if n_evaluated > 0:
        metrics = compute_paired_metrics(evaluated_records)
        transition_matrix = metrics["transition_matrix"]
        accuracy_a: float | None = metrics["accuracy_a"]
        accuracy_b: float | None = metrics["accuracy_b"]
        regression_rate: float | None = metrics["regression_rate"]
        recovery_rate: float | None = metrics["recovery_rate"]
        k_observed = int(transition_matrix["a1_b0_regression"])
    else:
        transition_matrix = {
            "a1_b1_both_correct": 0,
            "a1_b0_regression": 0,
            "a0_b1_recovery": 0,
            "a0_b0_both_wrong": 0,
        }
        accuracy_a = None
        accuracy_b = None
        regression_rate = None
        recovery_rate = None
        k_observed = 0

    return {
        "mode": "live_audit",
        "tier": tier,
        "tier_size_px": tier_size,
        "standard_size_px": standard_size,
        "deployment_id": deployment_id,
        "model_id": model_id,
        "seed": seed,
        "decision": str(final_decision),
        "statistical_decision": (
            str(statistical_decision) if statistical_decision is not None else None
        ),
        "stopped_reason": stopped_reason,
        "budget_exhausted": budget_exhausted,
        "n_evaluated": n_evaluated,
        "k_observed": k_observed,
        "stopped_checkpoint_index": stopped_cp_idx,
        "checkpoints_trajectory": trajectory,
        "transition_matrix": transition_matrix,
        "accuracy_a": accuracy_a,
        "accuracy_b": accuracy_b,
        "regression_rate": regression_rate,
        "recovery_rate": recovery_rate,
        "invalid_responses": {
            "invalid_a": invalid_a,
            "invalid_b": invalid_b,
            "invalid_total": invalid_total,
            "total_responses": total_responses,
            "valid_parse_rate": quality_metrics["valid_parse_rate"],
            "valid_parse_rate_a": quality_metrics["valid_rate_a"],
            "valid_parse_rate_b": quality_metrics["valid_rate_b"],
            "scoring_policy": INVALID_SCORING_POLICY,
            "scoring_policy_note": INVALID_SCORING_POLICY_NOTE,
        },
        "data_quality_gate": {
            "passed": quality_passed,
            "blocked_pass": blocked_pass,
            "min_valid_parse_rate": min_valid_rate,
            "observed_valid_parse_rate": quality_metrics["valid_parse_rate"],
            "observed_valid_rate_a": quality_metrics["valid_rate_a"],
            "observed_valid_rate_b": quality_metrics["valid_rate_b"],
            "valid_responses_a": quality_metrics["valid_a"],
            "valid_responses_b": quality_metrics["valid_b"],
            "reason": quality_reason,
        },
        "query_accounting": accounting.to_dict(),
        "budget": budget.snapshot(),
        "config": _config_to_dict(config),
        "stopping_bias_note": STOPPING_BIAS_NOTE,
    }
