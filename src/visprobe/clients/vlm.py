"""Vision-language model client protocol, OpenAI-compatible HTTP client, and mocks.

Uses only the Python standard library (:mod:`urllib.request`) for HTTP transport
so no additional third-party HTTP dependencies are required. API credentials are
read from environment variables (or constructor parameters) and are never
written to logs, exceptions, caches, or reports.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from visprobe.clients.cache import contains_sensitive_text

if TYPE_CHECKING:
    from visprobe.audit.budget import BudgetGuard

_MAX_ERROR_BODY_READ_BYTES: int = 65536
_AUTH_BEARER_RE = re.compile(r"(?i)(authorization\s*:\s*bearer\s+)\S+")
_SENSITIVE_QUERY_KEY_SUBSTRINGS: tuple[str, ...] = (
    "key",
    "token",
    "secret",
    "auth",
    "pass",
    "sig",
    "cred",
)

ENV_API_KEY: str = "VISPROBE_API_KEY"
ENV_BASE_URL: str = "VISPROBE_BASE_URL"
ENV_MODEL: str = "VISPROBE_MODEL"

DEFAULT_SYSTEM_PROMPT: str = (
    "Answer the visual question strictly with 'Yes' or 'No'."
)

RETRYABLE_HTTP_STATUSES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})

_LEADING_WRAPPER_CHARS: str = "*_`'\")(["
_ANSWER_PREFIX_RE = re.compile(r"^answer\s*:\s*", re.IGNORECASE)
_AMBIGUOUS_YES_NO_RE = re.compile(
    r"^(?:yes\s*(?:/|or)\s*no|no\s*(?:/|or)\s*yes)\b",
    re.IGNORECASE,
)
_LEADING_YES_NO_RE = re.compile(
    r"^(yes|no)(?:[*_`'\")\]]*(?=$|[\s.,!?;:—]|-(?=\s|$)))",
    re.IGNORECASE,
)


class VLMClientError(RuntimeError):
    """Base exception raised by VLM clients."""


class VLMConfigurationError(VLMClientError):
    """Raised when required client configuration or environment variables are missing."""


class VLMRequestError(VLMClientError):
    """Raised when an HTTP request to a VLM endpoint fails or returns invalid data."""


@dataclass(frozen=True)
class RawAnswer:
    """Raw and parsed response from a single Yes/No VLM query.

    Attributes:
        text: Unmodified raw textual response returned by the model.
        parsed: Parsed boolean answer (``True`` for Yes, ``False`` for No), or
            ``None`` if the response could not be unambiguously parsed
            (recorded as invalid rather than silently dropped).
        latency_s: Measured request latency in seconds.
        model_id: Model identifier reported by the backend or configured client.
    """

    text: str
    parsed: bool | None
    latency_s: float
    model_id: str

    @property
    def is_valid(self) -> bool:
        """Return ``True`` iff the raw text parsed unambiguously to Yes or No."""
        return self.parsed is not None


@runtime_checkable
class VLMClient(Protocol):
    """Protocol implemented by all synchronous Yes/No VLM clients.

    Every client must declare its non-secret deployment/endpoint identity and
    all request-affecting metadata so caching never collides across backends or
    silently falls back to placeholder defaults.
    """

    @property
    def deployment_id(self) -> str:
        """Stable non-secret deployment/endpoint namespace for cache isolation."""
        ...

    @property
    def model_id(self) -> str:
        """Configured model identifier used for requests and cache keys."""
        ...

    @property
    def system_prompt(self) -> str:
        """System prompt sent with each request (hashed into cache keys)."""
        ...

    @property
    def decoding_params(self) -> Mapping[str, Any]:
        """Deterministic decoding parameters (hashed into cache keys)."""
        ...

    def answer_yes_no(self, image_bytes: bytes, question: str) -> RawAnswer:
        """Query the VLM with encoded image bytes and a Yes/No question.

        Args:
            image_bytes: Encoded image bytes (e.g., PNG or JPEG).
            question: Binary Yes/No question text.

        Returns:
            Structured :class:`RawAnswer` containing raw text, parsed result
            (or ``None`` when invalid), measured latency, and model ID.
        """
        ...


def check_vlm_env(env: Mapping[str, str] | None = None) -> list[str]:
    """Return the names of any missing or blank required VLM environment variables.

    Args:
        env: Optional environment mapping (defaults to :data:`os.environ`).

    Returns:
        List of missing variable names among ``VISPROBE_API_KEY``,
        ``VISPROBE_BASE_URL``, and ``VISPROBE_MODEL``.
    """
    source = os.environ if env is None else env
    missing: list[str] = []
    for var_name in (ENV_API_KEY, ENV_BASE_URL, ENV_MODEL):
        value = source.get(var_name)
        if value is None or not value.strip():
            missing.append(var_name)
    return missing


def prompt_sha256(
    question: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Compute a deterministic SHA-256 hex digest for a prompt pair.

    Args:
        question: User visual question text.
        system_prompt: System instruction text paired with ``question``.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.
    """
    if not isinstance(question, str):
        raise TypeError(f"question must be a str, got {type(question).__name__}.")
    if not isinstance(system_prompt, str):
        raise TypeError(f"system_prompt must be a str, got {type(system_prompt).__name__}.")
    canonical = json.dumps(
        {"system_prompt": system_prompt, "question": question},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_yes_no(text: str | None) -> bool | None:
    """Robustly parse a Yes/No response while flagging ambiguous text as ``None``.

    Handles case variations, surrounding whitespace, common punctuation or
    markdown wrappers (e.g., ``"**Yes**."``, ``"No!"``), optional leading
    ``"Answer:"`` prefixes, and explanatory continuations that begin with a
    standalone ``Yes`` or ``No`` token (e.g., ``"Yes, a dog is visible."``).

    Explicitly rejects ambiguous or non-matching strings such as ``"Yes/No"``,
    ``"Yes or no"``, ``"Yesterday"``, ``"Nothing"``, ``"Not sure"``, ``"Maybe"``,
    and empty strings by returning ``None`` so callers can track invalid
    responses explicitly rather than silently dropping them.

    Args:
        text: Raw model output text (or ``None``).

    Returns:
        ``True`` for Yes, ``False`` for No, or ``None`` if unparseable.
    """
    if not isinstance(text, str):
        return None

    cleaned = text.strip()
    if not cleaned:
        return None

    # Strip leading markdown/quote wrappers while preserving inner structure.
    cleaned = cleaned.lstrip(_LEADING_WRAPPER_CHARS).strip()
    if not cleaned:
        return None

    prefix_match = _ANSWER_PREFIX_RE.match(cleaned)
    if prefix_match:
        cleaned = cleaned[prefix_match.end() :].lstrip(_LEADING_WRAPPER_CHARS).strip()
        if not cleaned:
            return None

    if _AMBIGUOUS_YES_NO_RE.match(cleaned):
        return None

    match = _LEADING_YES_NO_RE.match(cleaned)
    if not match:
        return None

    token = match.group(1).lower()
    return token == "yes"


def _detect_image_mime(image_bytes: bytes) -> str:
    """Detect common image MIME types from magic bytes with PNG fallback."""
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if len(image_bytes) >= 12 and image_bytes[:4] == b"RIFF" and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    return "image/png"


def _scrub_secret(message: str, secret: str) -> str:
    """Remove any accidental occurrence of ``secret`` from ``message``."""
    if secret and secret in message:
        return message.replace(secret, "[REDACTED]")
    return message


def _effective_port(scheme: str, port: int | None) -> int | None:
    """Return the effective TCP port for an HTTP/HTTPS scheme."""
    if port is not None:
        return port
    lowered = scheme.lower()
    if lowered == "https":
        return 443
    if lowered == "http":
        return 80
    return None


def _url_origin(url: str) -> tuple[str, str, int | None]:
    """Extract normalized ``(scheme, hostname, effective_port)`` origin tuple."""
    parsed = urllib.parse.urlsplit(url)
    scheme = parsed.scheme.lower()
    hostname = (parsed.hostname or "").lower()
    try:
        port = _effective_port(scheme, parsed.port)
    except ValueError:
        port = None
    return (scheme, hostname, port)


def _sanitize_url_for_display(url: str) -> str:
    """Return a safe endpoint description with userinfo, query, and fragment removed."""
    try:
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").lower()
        port = parsed.port
    except ValueError:
        stripped = url.split("?", 1)[0].split("#", 1)[0]
        return re.sub(r"://[^/\s]*@", "://[REDACTED]@", stripped)

    if scheme and hostname:
        host_display = f"[{hostname}]" if ":" in hostname else hostname
        omit_port = (scheme == "https" and port == 443) or (
            scheme == "http" and port == 80
        )
        netloc = (
            f"{host_display}:{port}"
            if port is not None and not omit_port
            else host_display
        )
        path = parsed.path.rstrip("/")
        return f"{scheme}://{netloc}{path}"

    stripped = url.split("?", 1)[0].split("#", 1)[0]
    return re.sub(r"://[^/\s]*@", "://[REDACTED]@", stripped)


def _build_endpoint_url(base_url: str) -> str:
    """Build the full chat-completions endpoint URL preserving any query string."""
    parsed = urllib.parse.urlsplit(base_url)
    path = parsed.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path = f"{path}/chat/completions"
    return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))


def _validate_budget_arg(budget: Any) -> None:
    """Validate optional ``budget`` guard passed to ``answer_yes_no``."""
    if budget is None:
        return
    if not (callable(getattr(budget, "spend", None)) and callable(getattr(budget, "can_spend", None))):
        raise TypeError(
            f"budget must provide spend() and can_spend(), got {type(budget).__name__}."
        )


def _request_has_authorization(req: urllib.request.Request) -> bool:
    """Return ``True`` if ``req`` carries an ``Authorization`` header."""
    for mapping in (req.headers, req.unredirected_hdrs):
        for key in mapping:
            if key.lower() == "authorization":
                return True
    return False


class _SafeHTTPRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that blocks cross-origin redirects carrying Authorization."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        new_parsed = urllib.parse.urlsplit(newurl)
        new_scheme = new_parsed.scheme.lower()
        if new_scheme not in ("http", "https"):
            try:
                fp.close()
            except Exception:
                pass
            raise VLMRequestError(
                f"Blocked HTTP {code} redirect to unsupported scheme {new_scheme!r}."
            )

        src_origin = _url_origin(req.full_url)
        dst_origin = _url_origin(newurl)
        if _request_has_authorization(req) and src_origin != dst_origin:
            try:
                fp.close()
            except Exception:
                pass
            raise VLMRequestError(
                f"Blocked cross-origin HTTP {code} redirect from "
                f"{_sanitize_url_for_display(req.full_url)} to "
                f"{_sanitize_url_for_display(newurl)} to prevent credential leakage."
            )

        redirect_budget = getattr(req, "_visprobe_budget", None)
        if redirect_budget is not None:
            if not redirect_budget.can_spend(1):
                try:
                    fp.close()
                except Exception:
                    pass
            redirect_budget.spend(1)

        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and redirect_budget is not None:
            setattr(new_req, "_visprobe_budget", redirect_budget)
        return new_req


def _extract_message_text(payload: Mapping[str, Any]) -> str:
    """Extract text content from an OpenAI-compatible chat completion JSON payload.

    Distinguishes structurally corrupted responses (missing/null/non-text
    ``content``, empty ``choices``, etc.) — which raise :class:`VLMRequestError`
    so they never pollute the cache — from well-formed textual answers whose
    content may still fail Yes/No parsing.
    """
    choices = payload.get("choices")
    if not isinstance(choices, list) or len(choices) == 0:
        raise VLMRequestError("Malformed chat completion response: missing non-empty 'choices'.")
    first = choices[0]
    if not isinstance(first, Mapping):
        raise VLMRequestError("Malformed chat completion response: choices[0] is not an object.")
    message = first.get("message")
    if not isinstance(message, Mapping):
        raise VLMRequestError("Malformed chat completion response: missing 'message' object.")
    if "content" not in message:
        raise VLMRequestError(
            "Malformed chat completion response: missing 'content' field in 'message'."
        )

    content = message["content"]
    if content is None:
        raise VLMRequestError(
            "Malformed chat completion response: 'message.content' is null."
        )
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        if len(content) == 0:
            raise VLMRequestError(
                "Malformed chat completion response: empty 'content' list."
            )
        parts: list[str] = []
        found_text_block = False
        for block in content:
            if not isinstance(block, Mapping):
                raise VLMRequestError(
                    "Malformed chat completion response: content block is not an object."
                )
            if block.get("type") == "text":
                text_val = block.get("text")
                if not isinstance(text_val, str):
                    raise VLMRequestError(
                        "Malformed chat completion response: text content block missing string 'text'."
                    )
                parts.append(text_val)
                found_text_block = True
        if not found_text_block:
            raise VLMRequestError(
                "Malformed chat completion response: 'content' list contains no text blocks."
            )
        return "".join(parts)
    raise VLMRequestError(
        f"Malformed chat completion response: unsupported content type {type(content).__name__}."
    )


class OpenAICompatibleClient:
    """OpenAI-compatible multimodal chat-completions client using :mod:`urllib`.

    Configuration may be passed explicitly to the constructor or loaded from the
    environment variables ``VISPROBE_API_KEY``, ``VISPROBE_BASE_URL``, and
    ``VISPROBE_MODEL``. Credentials are never exposed via ``repr``, exceptions,
    return payloads, cache keys, or cross-origin HTTP redirects.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        deployment_id: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 16,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        retry_backoff_s: float = 0.5,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        """Initialize the OpenAI-compatible VLM client.

        Args:
            api_key: Bearer API key. Falls back to ``VISPROBE_API_KEY``.
            base_url: Base endpoint URL (e.g., ``https://api.example.com/v1``).
                Falls back to ``VISPROBE_BASE_URL``.
            model: Model identifier string. Falls back to ``VISPROBE_MODEL``.
            deployment_id: Optional explicit non-secret deployment namespace for
                cache isolation. Defaults to ``"openai-compatible:<safe_endpoint>"``
                when ``base_url`` has no query parameters. Required whenever
                ``base_url`` contains query parameters so query-routed
                deployments cannot share cache entries without caching query
                strings.
            temperature: Sampling temperature (``>= 0.0``). Defaults to ``0.0``.
            max_tokens: Maximum completion tokens (``>= 1``). Defaults to ``16``.
            timeout_s: Per-attempt socket timeout in seconds (``> 0``).
            max_retries: Number of retry attempts after transient errors (``>= 0``).
            retry_backoff_s: Base exponential backoff delay in seconds (``>= 0``).
            system_prompt: System prompt sent with every Yes/No request.
            sleep_fn: Optional sleep callable used between retries (useful in tests).

        Raises:
            VLMConfigurationError: If required credentials/URL/model are missing,
                ``base_url`` has an unsupported scheme, or ``base_url`` contains
                query parameters without an explicit ``deployment_id``.
            ValueError: If numeric configuration bounds or ``deployment_id`` are invalid.
            TypeError: If arguments have invalid types.
        """
        resolved_key = os.environ.get(ENV_API_KEY) if api_key is None else api_key
        resolved_url = os.environ.get(ENV_BASE_URL) if base_url is None else base_url
        resolved_model = os.environ.get(ENV_MODEL) if model is None else model

        missing: list[str] = []
        if not isinstance(resolved_key, str) or not resolved_key.strip():
            missing.append(ENV_API_KEY)
        if not isinstance(resolved_url, str) or not resolved_url.strip():
            missing.append(ENV_BASE_URL)
        if not isinstance(resolved_model, str) or not resolved_model.strip():
            missing.append(ENV_MODEL)
        if missing:
            raise VLMConfigurationError(
                "Missing required VLM configuration environment variable(s): "
                f"{', '.join(missing)}."
            )

        assert isinstance(resolved_key, str)
        assert isinstance(resolved_url, str)
        assert isinstance(resolved_model, str)

        cleaned_url = resolved_url.strip()
        try:
            parsed_url = urllib.parse.urlsplit(cleaned_url)
            _ = parsed_url.port
        except ValueError:
            safe_invalid = _sanitize_url_for_display(cleaned_url)
            raise VLMConfigurationError(
                f"Invalid base_url {safe_invalid!r}: must be a valid http(s) URL with host."
            ) from None

        if parsed_url.scheme.lower() not in ("http", "https") or not parsed_url.hostname:
            safe_invalid = _sanitize_url_for_display(cleaned_url)
            raise VLMConfigurationError(
                f"Invalid base_url {safe_invalid!r}: must be an http(s) URL with host."
            )

        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise TypeError(f"temperature must be numeric, got {type(temperature).__name__}.")
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError(f"temperature must be finite and >= 0, got {temperature}.")

        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise TypeError(f"max_tokens must be an int, got {type(max_tokens).__name__}.")
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}.")

        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise TypeError(f"timeout_s must be numeric, got {type(timeout_s).__name__}.")
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s}.")

        if isinstance(max_retries, bool) or not isinstance(max_retries, int):
            raise TypeError(f"max_retries must be an int, got {type(max_retries).__name__}.")
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}.")

        if isinstance(retry_backoff_s, bool) or not isinstance(retry_backoff_s, (int, float)):
            raise TypeError(
                f"retry_backoff_s must be numeric, got {type(retry_backoff_s).__name__}."
            )
        if not math.isfinite(retry_backoff_s) or retry_backoff_s < 0.0:
            raise ValueError(f"retry_backoff_s must be finite and >= 0, got {retry_backoff_s}.")

        if not isinstance(system_prompt, str):
            raise TypeError(
                f"system_prompt must be a str, got {type(system_prompt).__name__}."
            )

        self._api_key: str = resolved_key.strip()
        self._base_url: str = cleaned_url
        self._endpoint: str = _build_endpoint_url(cleaned_url)
        self._safe_base_url: str = _sanitize_url_for_display(cleaned_url)
        self._safe_endpoint: str = _sanitize_url_for_display(self._endpoint)
        self._model: str = resolved_model.strip()

        if deployment_id is None:
            if parsed_url.query:
                raise VLMConfigurationError(
                    f"base_url {self._safe_base_url!r} contains query parameters that may "
                    "affect deployment routing; specify an explicit non-secret "
                    "deployment_id (or client.deployment_id in config) to isolate cache "
                    "entries without storing query strings in the cache."
                )
            self._deployment_id: str = f"openai-compatible:{self._safe_endpoint}"
        else:
            if not isinstance(deployment_id, str):
                raise TypeError(
                    f"deployment_id must be a str, got {type(deployment_id).__name__}."
                )
            stripped_dep = deployment_id.strip()
            if not stripped_dep:
                raise ValueError("deployment_id must be a non-empty string.")
            url_passwords = (
                {parsed_url.password, urllib.parse.unquote(parsed_url.password)}
                if parsed_url.password
                else set()
            )
            if (
                self._api_key in stripped_dep
                or any(pw and pw in stripped_dep for pw in url_passwords)
                or contains_sensitive_text(stripped_dep)
                or "?" in stripped_dep
                or "#" in stripped_dep
                or re.search(r"://[^/\s]*@", stripped_dep)
            ):
                raise ValueError(
                    "deployment_id must not contain API keys, URL credentials, query strings, or fragments."
                )
            self._deployment_id = stripped_dep

        self._temperature: float = float(temperature)
        self._max_tokens: int = max_tokens
        self._timeout_s: float = float(timeout_s)
        self._max_retries: int = max_retries
        self._retry_backoff_s: float = float(retry_backoff_s)
        self._system_prompt: str = system_prompt
        self._sleep: Callable[[float], None] = time.sleep if sleep_fn is None else sleep_fn
        self._opener: urllib.request.OpenerDirector = urllib.request.build_opener(
            _SafeHTTPRedirectHandler()
        )
        self._raw_query_suffix: str = f"?{parsed_url.query}" if parsed_url.query else ""
        self._raw_userinfo_prefix: str = (
            f"{parsed_url.netloc.rsplit('@', 1)[0]}@" if "@" in parsed_url.netloc else ""
        )
        self._secrets_to_scrub: tuple[str, ...] = self._collect_secrets(parsed_url)
        self._max_secret_len: int = max((len(s) for s in self._secrets_to_scrub), default=0)

    def _collect_secrets(self, parsed_url: urllib.parse.SplitResult) -> tuple[str, ...]:
        """Collect all configured credential strings that must be scrubbed from output."""
        candidates: set[str] = {self._api_key}
        quoted_key = urllib.parse.quote(self._api_key, safe="")
        if quoted_key:
            candidates.add(quoted_key)

        if parsed_url.password:
            candidates.add(parsed_url.password)
            unquoted_pw = urllib.parse.unquote(parsed_url.password)
            if unquoted_pw:
                candidates.add(unquoted_pw)
            if parsed_url.username and len(parsed_url.username) >= 3:
                candidates.add(parsed_url.username)
                unquoted_user = urllib.parse.unquote(parsed_url.username)
                if len(unquoted_user) >= 3:
                    candidates.add(unquoted_user)

        if parsed_url.query:
            candidates.add(parsed_url.query)
            for qk, qv in urllib.parse.parse_qsl(parsed_url.query, keep_blank_values=False):
                qk_lower = qk.lower()
                is_sensitive_key = any(
                    sub in qk_lower for sub in _SENSITIVE_QUERY_KEY_SUBSTRINGS
                )
                if (is_sensitive_key and len(qv) >= 4) or len(qv) >= 8:
                    candidates.add(qv)
                    quoted_v = urllib.parse.quote(qv, safe="")
                    if quoted_v:
                        candidates.add(quoted_v)

        filtered = [c for c in candidates if c]
        filtered.sort(key=len, reverse=True)
        return tuple(filtered)

    def _scrub_text(self, text: str) -> str:
        """Scrub API keys, URL credentials, query secrets, and bearer headers."""
        if not text:
            return text
        cleaned = text
        if self._endpoint != self._safe_endpoint and self._endpoint in cleaned:
            cleaned = cleaned.replace(self._endpoint, self._safe_endpoint)
        if self._base_url != self._safe_base_url and self._base_url in cleaned:
            cleaned = cleaned.replace(self._base_url, self._safe_base_url)
        if self._raw_userinfo_prefix and self._raw_userinfo_prefix in cleaned:
            cleaned = cleaned.replace(self._raw_userinfo_prefix, "[REDACTED]@")
        if self._raw_query_suffix and self._raw_query_suffix in cleaned:
            cleaned = cleaned.replace(self._raw_query_suffix, "")
        for secret in self._secrets_to_scrub:
            cleaned = _scrub_secret(cleaned, secret)
        cleaned = _AUTH_BEARER_RE.sub(r"\1[REDACTED]", cleaned)
        return cleaned

    def _open_request(self, request: urllib.request.Request) -> Any:
        """Send ``request`` using the redirect-safe opener."""
        return self._opener.open(request, timeout=self._timeout_s)

    def __repr__(self) -> str:
        """Return a safe representation that never exposes keys, URL creds, or query params."""
        return (
            f"OpenAICompatibleClient(base_url={self._safe_base_url!r}, "
            f"model={self._model!r}, deployment_id={self._deployment_id!r}, "
            f"timeout_s={self._timeout_s!r}, max_retries={self._max_retries!r})"
        )

    @property
    def deployment_id(self) -> str:
        """Non-secret deployment/endpoint namespace for cache isolation."""
        return self._deployment_id

    @property
    def model_id(self) -> str:
        """Configured model identifier."""
        return self._model

    @property
    def system_prompt(self) -> str:
        """System prompt sent on each request."""
        return self._system_prompt

    @property
    def decoding_params(self) -> dict[str, Any]:
        """Deterministic decoding parameter dictionary for cache keying."""
        return {
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }

    def answer_yes_no(
        self,
        image_bytes: bytes,
        question: str,
        *,
        budget: BudgetGuard | None = None,
    ) -> RawAnswer:
        """Send an image + Yes/No question to the chat completions endpoint.

        Encodes ``image_bytes`` as a base64 ``data:`` URL and sends an
        OpenAI-compatible multimodal request with bounded retries on transient
        HTTP/network failures. When ``budget`` is provided, every actual HTTP
        attempt (including retries) checks and deducts from ``budget`` before
        sending the request.

        Args:
            image_bytes: Non-empty encoded image bytes.
            question: Non-empty Yes/No question string.
            budget: Optional :class:`~visprobe.audit.budget.BudgetGuard` charged
                once per actual HTTP attempt (initial attempt + any retries).

        Returns:
            :class:`RawAnswer` with scrubbed model text, parsed boolean (or
            ``None``), latency in seconds, and model ID.

        Raises:
            TypeError: If ``image_bytes``, ``question``, or ``budget`` has an invalid type.
            ValueError: If ``image_bytes`` or ``question`` is empty.
            BudgetExceededError: If ``budget`` is exhausted before an initial
                request or before a retry attempt.
            VLMRequestError: If the request fails after retries, attempts a
                forbidden cross-origin redirect, or returns malformed
                JSON/response structure. Error messages never contain
                credentials or URL query parameters.
        """
        if not isinstance(image_bytes, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"image_bytes must be bytes-like, got {type(image_bytes).__name__}."
            )
        raw_bytes = bytes(image_bytes)
        if not raw_bytes:
            raise ValueError("image_bytes must be non-empty.")

        if not isinstance(question, str):
            raise TypeError(f"question must be a str, got {type(question).__name__}.")
        if not question.strip():
            raise ValueError("question must be a non-empty string.")
        _validate_budget_arg(budget)

        mime = _detect_image_mime(raw_bytes)
        b64_image = base64.b64encode(raw_bytes).decode("ascii")
        data_url = f"data:{mime};base64,{b64_image}"

        body_dict: dict[str, Any] = {
            "model": self._model,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "messages": [
                {"role": "system", "content": self._system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                },
            ],
        }
        body_bytes = json.dumps(body_dict, ensure_ascii=True).encode("utf-8")

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }

        total_attempts = self._max_retries + 1
        last_error: str = "Unknown error"

        for attempt in range(total_attempts):
            if budget is not None:
                budget.spend(1)

            request = urllib.request.Request(
                url=self._endpoint,
                data=body_bytes,
                headers=headers,
                method="POST",
            )
            if budget is not None:
                setattr(request, "_visprobe_budget", budget)

            start = time.monotonic()
            try:
                with self._open_request(request) as response:
                    resp_bytes = response.read()
                latency_s = time.monotonic() - start
            except urllib.error.HTTPError as exc:
                status = exc.code
                safe_detail = ""
                try:
                    err_body = exc.read(_MAX_ERROR_BODY_READ_BYTES + 1)
                    if isinstance(err_body, (bytes, bytearray)):
                        was_capped = len(err_body) > _MAX_ERROR_BODY_READ_BYTES
                        decoded = err_body[:_MAX_ERROR_BODY_READ_BYTES].decode(
                            "utf-8", errors="replace"
                        )
                        if was_capped and self._max_secret_len > 0:
                            trim = min(len(decoded), self._max_secret_len)
                            decoded = decoded[:-trim] if trim > 0 else decoded
                        # Scrub secrets BEFORE truncating so secrets crossing
                        # the truncation boundary can never leak a prefix.
                        safe_detail = self._scrub_text(decoded).strip()[:500]
                except Exception:
                    safe_detail = ""
                finally:
                    try:
                        exc.close()
                    except Exception:
                        pass

                last_error = f"HTTP {status} from {self._safe_endpoint}" + (
                    f": {safe_detail}" if safe_detail else ""
                )
                if status in RETRYABLE_HTTP_STATUSES and attempt < self._max_retries:
                    if budget is not None and not budget.can_spend(1):
                        budget.spend(1)
                    delay = self._retry_backoff_s * (2**attempt)
                    if delay > 0.0:
                        self._sleep(delay)
                    continue
                raise VLMRequestError(last_error) from None
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                TimeoutError,
                OSError,
            ) as exc:
                safe_reason = self._scrub_text(str(exc))
                last_error = f"Network error calling {self._safe_endpoint}: {safe_reason}"
                if attempt < self._max_retries:
                    if budget is not None and not budget.can_spend(1):
                        budget.spend(1)
                    delay = self._retry_backoff_s * (2**attempt)
                    if delay > 0.0:
                        self._sleep(delay)
                    continue
                raise VLMRequestError(
                    f"Failed after {total_attempts} attempt(s): {last_error}"
                ) from None

            try:
                payload = json.loads(resp_bytes.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                safe_exc = self._scrub_text(str(exc))
                raise VLMRequestError(
                    f"Invalid JSON response from {self._safe_endpoint}: {safe_exc}"
                ) from None

            if not isinstance(payload, Mapping):
                raise VLMRequestError(
                    f"Malformed response from {self._safe_endpoint}: expected JSON object."
                )

            raw_text = _extract_message_text(payload)
            safe_text = self._scrub_text(raw_text)
            returned_model = payload.get("model")
            model_id = (
                self._scrub_text(returned_model)
                if isinstance(returned_model, str) and returned_model.strip()
                else self._model
            )
            return RawAnswer(
                text=safe_text,
                parsed=parse_yes_no(safe_text),
                latency_s=latency_s,
                model_id=model_id,
            )

        raise VLMRequestError(f"Failed after {total_attempts} attempt(s): {last_error}")


class MockVLMClient:
    """Deterministic in-memory mock VLM client for unit tests and offline runs.

    Supports either a preset response sequence, a deterministic rule function
    ``responder(image_bytes, question) -> str``, or a constant fallback text.
    Records lightweight call metadata (image SHA-256 and question) for test
    assertions.
    """

    def __init__(
        self,
        *,
        responses: Sequence[str] | None = None,
        responder: Callable[[bytes, str], str] | None = None,
        default_response: str = "Yes",
        cycle: bool = False,
        model_id: str = "mock-vlm-v1",
        deployment_id: str = "mock:default",
        latency_s: float = 0.0,
        decoding_params: Mapping[str, Any] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        """Initialize the deterministic mock VLM client.

        Args:
            responses: Optional ordered sequence of raw text answers returned on
                consecutive calls.
            responder: Optional deterministic callable ``(image_bytes, question) -> str``.
                Mutually exclusive with ``responses``.
            default_response: Fallback answer used when neither ``responses`` nor
                ``responder`` is supplied.
            cycle: If ``True`` and ``responses`` is set, wrap around once exhausted;
                otherwise raise :class:`VLMClientError` when exhausted.
            model_id: Model identifier reported in :class:`RawAnswer`.
            deployment_id: Non-secret deployment namespace for cache isolation.
            latency_s: Synthetic latency value reported in :class:`RawAnswer`.
            decoding_params: Optional decoding parameter dict for cache keying.
            system_prompt: System prompt associated with this client.
        """
        if responses is not None and responder is not None:
            raise ValueError("Specify at most one of 'responses' or 'responder'.")
        if responses is not None and len(responses) == 0:
            raise ValueError("responses must be non-empty when provided.")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        if not isinstance(deployment_id, str) or not deployment_id.strip():
            raise ValueError("deployment_id must be a non-empty string.")

        self._responses: tuple[str, ...] | None = (
            tuple(responses) if responses is not None else None
        )
        self._responder: Callable[[bytes, str], str] | None = responder
        self._default_response: str = default_response
        self._cycle: bool = cycle
        self._model_id: str = model_id
        self._deployment_id: str = deployment_id.strip()
        self._latency_s: float = float(latency_s)
        self._decoding_params: dict[str, Any] = (
            dict(decoding_params)
            if decoding_params is not None
            else {"temperature": 0.0, "max_tokens": 16}
        )
        self._system_prompt: str = system_prompt
        self._index: int = 0
        self._calls: list[tuple[str, str]] = []

    @property
    def deployment_id(self) -> str:
        """Reported mock deployment namespace for cache isolation."""
        return self._deployment_id

    @property
    def model_id(self) -> str:
        """Reported mock model identifier."""
        return self._model_id

    @property
    def system_prompt(self) -> str:
        """Associated system prompt."""
        return self._system_prompt

    @property
    def decoding_params(self) -> dict[str, Any]:
        """Copy of decoding parameters for cache keying."""
        return dict(self._decoding_params)

    @property
    def call_count(self) -> int:
        """Total number of :meth:`answer_yes_no` invocations recorded."""
        return len(self._calls)

    @property
    def calls(self) -> tuple[tuple[str, str], ...]:
        """Chronological log of ``(image_sha256, question)`` tuples received."""
        return tuple(self._calls)

    def answer_yes_no(
        self,
        image_bytes: bytes,
        question: str,
        *,
        budget: BudgetGuard | None = None,
    ) -> RawAnswer:
        """Return a deterministic :class:`RawAnswer` according to configured rules."""
        if not isinstance(image_bytes, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"image_bytes must be bytes-like, got {type(image_bytes).__name__}."
            )
        raw_bytes = bytes(image_bytes)
        if not raw_bytes:
            raise ValueError("image_bytes must be non-empty.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")
        _validate_budget_arg(budget)

        if budget is not None:
            budget.spend(1)

        img_digest = hashlib.sha256(raw_bytes).hexdigest()
        self._calls.append((img_digest, question))

        if self._responder is not None:
            text = self._responder(raw_bytes, question)
        elif self._responses is not None:
            if self._index >= len(self._responses):
                if self._cycle:
                    self._index = 0
                else:
                    raise VLMClientError(
                        f"MockVLMClient exhausted all {len(self._responses)} preset responses."
                    )
            text = self._responses[self._index]
            self._index += 1
        else:
            text = self._default_response

        return RawAnswer(
            text=text,
            parsed=parse_yes_no(text),
            latency_s=self._latency_s,
            model_id=self._model_id,
        )
