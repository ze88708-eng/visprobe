"""Traceable SQLite cache for VLM query responses.

Cache keys uniquely incorporate:
    1. ``deployment_id`` (non-secret model deployment/endpoint namespace)
    2. ``image_hash`` (SHA-256 of canonical preprocessed image bytes)
    3. ``model_id``
    4. ``prompt_hash`` (SHA-256 of system prompt + question)
    5. ``decoding_params`` (canonical sorted JSON serialization)
    6. ``preprocess_version``

Stores raw response text, parsed boolean outcome (preserving ``None`` for
unparseable/invalid outputs), and UTC ISO-8601 creation timestamp. Credentials
and API keys are never accepted or stored.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CACHE_KEY_VERSION: int = 2

_FORBIDDEN_SECRET_KEYS: frozenset[str] = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "access_token",
        "auth_token",
        "bearer",
        "secret",
        "password",
    }
)

_SENSITIVE_TEXT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)\bauthorization\s*:\s*bearer\s+(?!\[REDACTED\])\S+"),
    re.compile(r"(?i)\bbearer\s+(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{6,}"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{6,}"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|"
        r"secret[_-]?key|password)\s*[:=]\s*['\"]?(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{4,}"
    ),
)
_URL_USERINFO_RE = re.compile(r"://[^/\s]*@")

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?i)(\bauthorization\s*:\s*bearer\s+)(?!\[REDACTED\])\S+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)(\bbearer\s+)(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{6,}"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"\bsk-[A-Za-z0-9_-]{6,}"),
        "[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)(\b(?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|"
            r"secret[_-]?key|password)\s*[:=]\s*['\"]?)(?!\[REDACTED\])[A-Za-z0-9._~+/=-]{4,}"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(://)(?!\[REDACTED\]@)[^/\s@]+@"),
        r"\1[REDACTED]@",
    ),
)

_RUNTIME_SECRET_ENV_VARS: tuple[str, ...] = (
    "VISPROBE_API_KEY",
    "VISPROBE_AGENT_API_KEY",
)


def runtime_env_secrets() -> tuple[str, ...]:
    """Return non-empty API key values currently set in environment variables."""
    found: set[str] = set()
    for var_name in _RUNTIME_SECRET_ENV_VARS:
        raw = os.environ.get(var_name, "").strip()
        if len(raw) >= 4:
            found.add(raw)
            quoted = urllib.parse.quote(raw, safe="")
            if len(quoted) >= 4:
                found.add(quoted)
    return tuple(sorted(found, key=len, reverse=True))


def redact_sensitive_text(
    text: str,
    *,
    extra_secrets: Sequence[str] = (),
) -> str:
    """Scrub explicit secrets and common credential patterns from ``text``."""
    if not isinstance(text, str) or not text:
        return text
    cleaned = text
    ordered_secrets = sorted(
        {s for s in extra_secrets if isinstance(s, str) and s},
        key=len,
        reverse=True,
    )
    for secret in ordered_secrets:
        if secret in cleaned:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    for pattern, replacement in _REDACTION_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def redact_sensitive_value(
    value: Any,
    *,
    extra_secrets: Sequence[str] = (),
) -> Any:
    """Recursively scrub secrets from strings, mappings, lists, and tuples."""
    if isinstance(value, str):
        return redact_sensitive_text(value, extra_secrets=extra_secrets)
    if isinstance(value, Mapping):
        return {
            (
                redact_sensitive_text(k, extra_secrets=extra_secrets)
                if isinstance(k, str)
                else k
            ): redact_sensitive_value(v, extra_secrets=extra_secrets)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_sensitive_value(item, extra_secrets=extra_secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(
            redact_sensitive_value(item, extra_secrets=extra_secrets) for item in value
        )
    return value


def _require_non_empty_str(name: str, value: object) -> str:
    """Validate that ``value`` is a non-empty string."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}.")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def contains_sensitive_text(
    text: str,
    *,
    extra_secrets: Sequence[str] = (),
) -> bool:
    """Return ``True`` if ``text`` appears to contain credential or secret material."""
    if not isinstance(text, str) or not text:
        return False
    for secret in extra_secrets:
        if isinstance(secret, str) and secret and secret in text:
            return True
    return any(pattern.search(text) is not None for pattern in _SENSITIVE_TEXT_PATTERNS)


def _validate_deployment_id(deployment_id: str) -> str:
    """Validate that ``deployment_id`` is non-empty and free of embedded credentials."""
    cleaned = _require_non_empty_str("deployment_id", deployment_id)
    if _URL_USERINFO_RE.search(cleaned) or "?" in cleaned or "#" in cleaned:
        raise ValueError(
            "deployment_id must not contain URL userinfo, query parameters, or fragments."
        )
    if contains_sensitive_text(cleaned):
        raise ValueError("Refusing to include credential-like material in deployment_id.")
    return cleaned


_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "authorization",
    "secret",
    "password",
)


def _assert_no_secret_keys(obj: object) -> None:
    """Reject mappings containing credential-like keys to prevent secret leakage."""
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if isinstance(key, str):
                lowered = key.strip().lower()
                if lowered in _FORBIDDEN_SECRET_KEYS or any(
                    sub in lowered for sub in _FORBIDDEN_SUBSTRINGS
                ):
                    raise ValueError(
                        f"Refusing to cache sensitive key {key!r} inside decoding_params."
                    )
            _assert_no_secret_keys(value)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_secret_keys(item)


def _canonical_json(data: Mapping[str, Any]) -> str:
    """Serialize ``data`` into deterministic sorted compact JSON."""
    if not isinstance(data, Mapping):
        raise TypeError(f"decoding_params must be a mapping, got {type(data).__name__}.")
    _assert_no_secret_keys(data)
    try:
        return json.dumps(
            dict(data),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"decoding_params must be JSON-serializable: {exc}") from exc


@dataclass(frozen=True)
class CacheKey:
    """Composite cache key covering all inputs that affect a VLM answer.

    Attributes:
        image_hash: SHA-256 hex digest of the canonical preprocessed image.
        model_id: Target VLM model identifier.
        prompt_hash: SHA-256 hex digest of the prompt (system prompt + question).
        decoding_params: Decoding settings (e.g., temperature, max_tokens).
        preprocess_version: Identifier for the image preprocessing pipeline.
        deployment_id: Non-secret deployment/endpoint namespace isolating
            distinct backends that may serve different models under the same
            ``model_id``. Never contains API keys or credentials.
    """

    image_hash: str
    model_id: str
    prompt_hash: str
    decoding_params: Mapping[str, Any]
    preprocess_version: str
    deployment_id: str = "default"

    def __post_init__(self) -> None:
        _require_non_empty_str("image_hash", self.image_hash)
        _require_non_empty_str("model_id", self.model_id)
        _require_non_empty_str("prompt_hash", self.prompt_hash)
        _require_non_empty_str("preprocess_version", self.preprocess_version)
        _validate_deployment_id(self.deployment_id)
        # Validate JSON serializability and absence of secret keys immediately.
        _canonical_json(self.decoding_params)

    def canonical_decoding_json(self) -> str:
        """Return deterministic canonical JSON for :attr:`decoding_params`."""
        return _canonical_json(self.decoding_params)

    def digest(self) -> str:
        """Compute the versioned SHA-256 composite cache key across all dimensions."""
        payload = json.dumps(
            {
                "cache_key_version": CACHE_KEY_VERSION,
                "deployment_id": self.deployment_id,
                "image_hash": self.image_hash,
                "model_id": self.model_id,
                "prompt_hash": self.prompt_hash,
                "decoding_json": self.canonical_decoding_json(),
                "preprocess_version": self.preprocess_version,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CacheEntry:
    """A single persisted VLM response stored in :class:`SQLiteCache`.

    Attributes:
        cache_key: Composite SHA-256 primary key.
        deployment_id: Non-secret deployment/endpoint namespace.
        image_hash: SHA-256 digest of the preprocessed image.
        model_id: Model identifier.
        prompt_hash: SHA-256 digest of the prompt.
        decoding_json: Canonical JSON of decoding parameters.
        preprocess_version: Preprocessing pipeline version string.
        raw_text: Model response text (checked to exclude sensitive secrets).
        parsed: Parsed boolean answer, or ``None`` if unparseable/invalid.
        created_at: UTC ISO-8601 timestamp when the entry was recorded.
    """

    cache_key: str
    image_hash: str
    model_id: str
    prompt_hash: str
    decoding_json: str
    preprocess_version: str
    raw_text: str
    parsed: bool | None
    created_at: str
    deployment_id: str = ""


def _encode_parsed(parsed: bool | None) -> int | None:
    """Convert ``bool | None`` to SQLite integer representation (``1``, ``0``, ``None``)."""
    if parsed is None:
        return None
    if not isinstance(parsed, bool):
        raise TypeError(f"parsed must be bool or None, got {type(parsed).__name__}.")
    return 1 if parsed else 0


def _decode_parsed(value: int | None) -> bool | None:
    """Convert SQLite integer representation back to ``bool | None``."""
    if value is None:
        return None
    return bool(value)


class SQLiteCache:
    """Persistent SQLite-backed cache for deterministic VLM response reuse.

    Never stores API keys or authentication headers. Supports both file-backed
    databases and ``":memory:"`` databases for testing.
    """

    def __init__(self, db_path: str | Path) -> None:
        """Open (or create) the SQLite cache database at ``db_path``.

        Args:
            db_path: Path to the SQLite database file, or ``":memory:"``.
        """
        raw_path = str(db_path)
        if raw_path != ":memory:":
            path_obj = Path(db_path)
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            self._db_path: str = str(path_obj)
        else:
            self._db_path = ":memory:"

        self._conn: sqlite3.Connection = sqlite3.connect(self._db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        """Create or migrate the cache table schema without reusing legacy keys."""
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vlm_cache (
                    cache_key TEXT PRIMARY KEY,
                    deployment_id TEXT NOT NULL DEFAULT '',
                    image_hash TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    prompt_hash TEXT NOT NULL,
                    decoding_json TEXT NOT NULL,
                    preprocess_version TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    parsed INTEGER,
                    created_at TEXT NOT NULL
                )
                """
            )
            existing_cols = {
                row[1] for row in self._conn.execute("PRAGMA table_info(vlm_cache)")
            }
            if "deployment_id" not in existing_cols:
                self._conn.execute(
                    "ALTER TABLE vlm_cache ADD COLUMN deployment_id TEXT NOT NULL DEFAULT ''"
                )

    @property
    def db_path(self) -> str:
        """Path string of the underlying SQLite database."""
        return self._db_path

    def get(self, key: CacheKey) -> CacheEntry | None:
        """Look up a cached response by composite :class:`CacheKey`.

        Args:
            key: Composite :class:`CacheKey`.

        Returns:
            Matching :class:`CacheEntry` if present, otherwise ``None``.
        """
        if not isinstance(key, CacheKey):
            raise TypeError(f"key must be a CacheKey, got {type(key).__name__}.")
        digest = key.digest()
        row = self._conn.execute(
            """
            SELECT
                cache_key,
                deployment_id,
                image_hash,
                model_id,
                prompt_hash,
                decoding_json,
                preprocess_version,
                raw_text,
                parsed,
                created_at
            FROM vlm_cache
            WHERE cache_key = ?
            """,
            (digest,),
        ).fetchone()
        if row is None:
            return None
        return CacheEntry(
            cache_key=row[0],
            deployment_id=row[1],
            image_hash=row[2],
            model_id=row[3],
            prompt_hash=row[4],
            decoding_json=row[5],
            preprocess_version=row[6],
            raw_text=row[7],
            parsed=_decode_parsed(row[8]),
            created_at=row[9],
        )

    def put(
        self,
        key: CacheKey,
        raw_text: str,
        parsed: bool | None,
        *,
        created_at: str | None = None,
    ) -> CacheEntry:
        """Insert or update a cached response entry.

        Args:
            key: Composite :class:`CacheKey`.
            raw_text: Model output text (rejected if containing credential patterns).
            parsed: Parsed boolean answer, or ``None`` if invalid/unparseable.
            created_at: Optional UTC ISO-8601 timestamp string. Defaults to the
                current UTC time.

        Returns:
            The persisted :class:`CacheEntry`.

        Raises:
            ValueError: If ``raw_text`` appears to contain unredacted credentials.
        """
        if not isinstance(key, CacheKey):
            raise TypeError(f"key must be a CacheKey, got {type(key).__name__}.")
        if not isinstance(raw_text, str):
            raise TypeError(f"raw_text must be a str, got {type(raw_text).__name__}.")
        if contains_sensitive_text(raw_text):
            raise ValueError(
                "Refusing to cache response text containing sensitive credential material."
            )

        encoded_parsed = _encode_parsed(parsed)
        timestamp = (
            datetime.now(timezone.utc).isoformat()
            if created_at is None
            else _require_non_empty_str("created_at", created_at)
        )
        digest = key.digest()
        decoding_json = key.canonical_decoding_json()

        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO vlm_cache (
                    cache_key,
                    deployment_id,
                    image_hash,
                    model_id,
                    prompt_hash,
                    decoding_json,
                    preprocess_version,
                    raw_text,
                    parsed,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    digest,
                    key.deployment_id,
                    key.image_hash,
                    key.model_id,
                    key.prompt_hash,
                    decoding_json,
                    key.preprocess_version,
                    raw_text,
                    encoded_parsed,
                    timestamp,
                ),
            )

        return CacheEntry(
            cache_key=digest,
            deployment_id=key.deployment_id,
            image_hash=key.image_hash,
            model_id=key.model_id,
            prompt_hash=key.prompt_hash,
            decoding_json=decoding_json,
            preprocess_version=key.preprocess_version,
            raw_text=raw_text,
            parsed=parsed,
            created_at=timestamp,
        )

    def count(self) -> int:
        """Return the total number of cached entries."""
        row = self._conn.execute("SELECT COUNT(*) FROM vlm_cache").fetchone()
        return int(row[0]) if row is not None else 0

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def __enter__(self) -> SQLiteCache:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
