"""POPE dataset manifest adapter for VisProbe.

This module provides a lightweight, validated adapter for manifests derived
from the **POPE** (Polling-based Object Probing Evaluation) benchmark:

    Yifan Li, Yifan Du, Kun Zhou, Jinpeng Wang, Wayne Xin Zhao, and Ji-Rong Wen.
    "Evaluating Object Hallucination in Large Vision-Language Models."
    EMNLP 2023.

Data availability and redistribution notice:
    VisProbe does **not** redistribute POPE annotations or underlying images
    (e.g., MSCOCO images). Users must obtain the POPE benchmark data and
    corresponding images independently under their respective licenses and
    prepare a local JSONL manifest containing the fields required by
    :class:`EvalItem`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_MANIFEST_FIELDS: tuple[str, ...] = (
    "item_id",
    "source_id",
    "image_path",
    "question",
    "label",
)


def _require_non_empty_str(name: str, value: object, *, context: str = "") -> str:
    """Validate that ``value`` is a non-empty string."""
    prefix = f"{context}: " if context else ""
    if not isinstance(value, str):
        raise TypeError(f"{prefix}{name} must be a string, got {type(value).__name__}.")
    if not value.strip():
        raise ValueError(f"{prefix}{name} must be a non-empty string.")
    return value


def _parse_manifest_label(value: object, *, context: str = "") -> bool:
    """Parse and validate a binary Yes/No ground-truth label from JSONL.

    Accepts JSON booleans (``True`` / ``False``) as well as POPE-style string
    labels (``"yes"`` / ``"no"``, case-insensitive). All other types or values
    (including integers such as ``0``/``1`` or ambiguous strings) are rejected.
    """
    prefix = f"{context}: " if context else ""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == "yes":
            return True
        if normalized == "no":
            return False
    raise ValueError(
        f"{prefix}label must be a boolean or 'yes'/'no' string, got {value!r}."
    )


@dataclass(frozen=True)
class EvalItem:
    """A single binary visual question-answering evaluation item.

    Attributes:
        item_id: Unique identifier for this question item within a manifest.
        source_id: Identifier of the underlying source image (used for
            source-image deduplication to prevent cross-question correlation).
        image_path: Local path to the source image file.
        question: Binary Yes/No question posed about the image.
        label: Ground-truth binary answer (``True`` for Yes, ``False`` for No).
    """

    item_id: str
    source_id: str
    image_path: str
    question: str
    label: bool

    def __post_init__(self) -> None:
        _require_non_empty_str("item_id", self.item_id)
        _require_non_empty_str("source_id", self.source_id)
        _require_non_empty_str("image_path", self.image_path)
        _require_non_empty_str("question", self.question)
        if not isinstance(self.label, bool):
            raise TypeError(f"label must be a bool, got {type(self.label).__name__}.")


def load_manifest(
    path: str | Path,
    *,
    deduplicate_source_id: bool = False,
) -> list[EvalItem]:
    """Load and validate a POPE-derived JSONL evaluation manifest.

    Each non-empty line must be a JSON object containing the required fields
    ``item_id``, ``source_id``, ``image_path``, ``question``, and ``label``.
    Duplicate ``item_id`` values are always rejected. When
    ``deduplicate_source_id`` is ``True``, only the first item encountered for
    each ``source_id`` is kept in deterministic file order.

    Args:
        path: Path to the local JSONL manifest file.
        deduplicate_source_id: If ``True``, keep only the first item per unique
            ``source_id`` to enforce one-question-per-source-image isolation.
            Defaults to ``False``.

    Returns:
        Validated list of :class:`EvalItem` instances in manifest order.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If any line has invalid JSON, missing fields, invalid field
            values, invalid labels, or duplicate ``item_id`` values.
        TypeError: If ``deduplicate_source_id`` is not a ``bool`` or a field
            has an invalid type.
    """
    if not isinstance(deduplicate_source_id, bool):
        raise TypeError(
            f"deduplicate_source_id must be a bool, got {type(deduplicate_source_id).__name__}."
        )

    manifest_path = Path(path)
    items: list[EvalItem] = []
    seen_item_ids: set[str] = set()
    seen_source_ids: set[str] = set()

    with manifest_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue

            context = f"{manifest_path}:{line_no}"
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{context}: invalid JSON ({exc.msg}).") from exc

            if not isinstance(record, Mapping):
                raise ValueError(
                    f"{context}: expected a JSON object, got {type(record).__name__}."
                )

            missing = [field for field in REQUIRED_MANIFEST_FIELDS if field not in record]
            if missing:
                raise ValueError(
                    f"{context}: missing required field(s): {', '.join(missing)}."
                )

            item_id = _require_non_empty_str("item_id", record["item_id"], context=context)
            source_id = _require_non_empty_str("source_id", record["source_id"], context=context)
            image_path = _require_non_empty_str(
                "image_path", record["image_path"], context=context
            )
            question = _require_non_empty_str("question", record["question"], context=context)
            label = _parse_manifest_label(record["label"], context=context)

            if item_id in seen_item_ids:
                raise ValueError(f"{context}: duplicate item_id {item_id!r}.")
            seen_item_ids.add(item_id)

            if deduplicate_source_id:
                if source_id in seen_source_ids:
                    continue
                seen_source_ids.add(source_id)

            items.append(
                EvalItem(
                    item_id=item_id,
                    source_id=source_id,
                    image_path=image_path,
                    question=question,
                    label=label,
                )
            )

    return items


def manifest_summary(items: Sequence[EvalItem]) -> dict[str, Any]:
    """Compute item count, source-image uniqueness, and Yes/No label balance.

    Args:
        items: Sequence of validated :class:`EvalItem` objects.

    Returns:
        Dictionary containing total item count, unique source count, Yes/No
        counts and proportions, balance ratio (``min(yes, no) / max(yes, no)``),
        and exact-balance flag.

    Raises:
        TypeError: If any element is not an :class:`EvalItem`.
    """
    for idx, item in enumerate(items):
        if not isinstance(item, EvalItem):
            raise TypeError(
                f"items[{idx}] must be an EvalItem, got {type(item).__name__}."
            )

    total = len(items)
    yes_count = sum(1 for item in items if item.label)
    no_count = total - yes_count
    unique_sources = len({item.source_id for item in items})
    duplicate_source_count = total - unique_sources

    if total == 0:
        yes_ratio = 0.0
        no_ratio = 0.0
        balance_ratio = 1.0
    else:
        yes_ratio = yes_count / total
        no_ratio = no_count / total
        max_side = max(yes_count, no_count)
        balance_ratio = min(yes_count, no_count) / max_side if max_side > 0 else 1.0

    return {
        "total_items": total,
        "unique_source_ids": unique_sources,
        "duplicate_source_count": duplicate_source_count,
        "yes_count": yes_count,
        "no_count": no_count,
        "yes_ratio": yes_ratio,
        "no_ratio": no_ratio,
        "yes_no_diff": yes_count - no_count,
        "balance_ratio": balance_ratio,
        "is_balanced": total > 0 and yes_count == no_count,
    }
