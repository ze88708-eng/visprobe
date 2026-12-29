"""VLM client abstractions, OpenAI-compatible HTTP client, and SQLite cache."""

from __future__ import annotations

from visprobe.clients.cache import (
    CACHE_KEY_VERSION,
    CacheEntry,
    CacheKey,
    SQLiteCache,
    contains_sensitive_text,
)
from visprobe.clients.vlm import (
    DEFAULT_SYSTEM_PROMPT,
    ENV_API_KEY,
    ENV_BASE_URL,
    ENV_MODEL,
    MockVLMClient,
    OpenAICompatibleClient,
    RawAnswer,
    VLMClient,
    VLMClientError,
    VLMConfigurationError,
    VLMRequestError,
    check_vlm_env,
    parse_yes_no,
    prompt_sha256,
)

__all__ = [
    "CACHE_KEY_VERSION",
    "CacheEntry",
    "CacheKey",
    "DEFAULT_SYSTEM_PROMPT",
    "ENV_API_KEY",
    "ENV_BASE_URL",
    "ENV_MODEL",
    "MockVLMClient",
    "OpenAICompatibleClient",
    "RawAnswer",
    "SQLiteCache",
    "VLMClient",
    "VLMClientError",
    "VLMConfigurationError",
    "VLMRequestError",
    "check_vlm_env",
    "contains_sensitive_text",
    "parse_yes_no",
    "prompt_sha256",
]
