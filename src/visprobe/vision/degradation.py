"""Deterministic Pillow-based image degradation transforms.

Implements resolution degradation by downsampling to a lower target long-edge
size (``tier_size``) and restoring back to the standard long-edge dimensions
(``standard_size``, default ``512``) using a fixed deterministic interpolation
filter (:attr:`PIL.Image.Resampling.BICUBIC`). Restoring to the exact standard
dimensions isolates visual detail loss from input-size changes.

All operations normalize images to ``"RGB"`` mode and introduce no randomness.
"""

from __future__ import annotations

import hashlib
import io
import re

from PIL import Image

DEFAULT_STANDARD_SIZE: int = 512
DEFAULT_RESAMPLE: Image.Resampling = Image.Resampling.BICUBIC
PREPROCESS_VERSION: str = "v1-bicubic-rgb-png"

_TIER_PATTERN = re.compile(r"^\s*(\d+)\s*(?:px)?\s*$", re.IGNORECASE)


def _require_positive_int(name: str, value: int) -> int:
    """Validate that ``value`` is a positive built-in integer (excluding ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}.")
    return value


def _require_pil_image(image: Image.Image) -> Image.Image:
    """Validate that ``image`` is a non-empty Pillow image."""
    if not isinstance(image, Image.Image):
        raise TypeError(f"image must be a PIL.Image.Image, got {type(image).__name__}.")
    width, height = image.size
    if width < 1 or height < 1:
        raise ValueError(f"image must have positive dimensions, got {(width, height)}.")
    return image


def _compute_long_edge_size(width: int, height: int, target_long_edge: int) -> tuple[int, int]:
    """Compute aspect-ratio-preserving ``(new_width, new_height)`` for ``target_long_edge``."""
    if width >= height:
        new_width = target_long_edge
        new_height = max(1, int(round(height * target_long_edge / width)))
    else:
        new_height = target_long_edge
        new_width = max(1, int(round(width * target_long_edge / height)))
    return new_width, new_height


def parse_tier_size(tier: str | int) -> int:
    """Parse a tier specification such as ``"128px"``, ``"128"``, or ``128`` into pixels.

    Args:
        tier: Tier identifier string or positive integer pixel size.

    Returns:
        Positive integer long-edge pixel size.

    Raises:
        TypeError: If ``tier`` is neither ``str`` nor ``int`` (or is ``bool``).
        ValueError: If ``tier`` cannot be parsed into a positive pixel size.
    """
    if isinstance(tier, bool):
        raise TypeError("tier must be a string or int, got bool.")
    if isinstance(tier, int):
        return _require_positive_int("tier", tier)
    if not isinstance(tier, str):
        raise TypeError(f"tier must be a string or int, got {type(tier).__name__}.")
    match = _TIER_PATTERN.match(tier)
    if not match:
        raise ValueError(
            f"Cannot parse pixel size from tier {tier!r}; expected e.g. '256px', '128px', or '96'."
        )
    return _require_positive_int("tier", int(match.group(1)))


def resize_long_edge(
    image: Image.Image,
    size: int,
    *,
    resample: Image.Resampling = DEFAULT_RESAMPLE,
) -> Image.Image:
    """Resize an image so its longer edge equals ``size``, preserving aspect ratio.

    The image is first normalized to ``"RGB"`` mode so all downstream processing
    and hashing operate on a consistent 3-channel representation. A fixed
    deterministic resampling filter (default ``BICUBIC``) is used.

    Args:
        image: Input Pillow image.
        size: Desired length in pixels of the longer edge (``size >= 1``).
        resample: Fixed Pillow resampling filter. Defaults to ``BICUBIC``.

    Returns:
        New ``"RGB"`` Pillow image with ``max(width, height) == size``.

    Raises:
        TypeError: If ``image`` is not a Pillow image or ``size`` is not an ``int``.
        ValueError: If ``size < 1`` or ``image`` has non-positive dimensions.
    """
    img = _require_pil_image(image)
    target = _require_positive_int("size", size)
    rgb = img.convert("RGB")
    width, height = rgb.size
    new_size = _compute_long_edge_size(width, height, target)
    if new_size == (width, height):
        return rgb.copy()
    return rgb.resize(new_size, resample=resample)


def degrade(
    image: Image.Image,
    tier_size: int,
    standard_size: int = DEFAULT_STANDARD_SIZE,
    *,
    resample: Image.Resampling = DEFAULT_RESAMPLE,
) -> Image.Image:
    """Apply deterministic resolution degradation and restore to ``standard_size``.

    The input image is first normalized to the standard long-edge representation
    (``standard_size``). When ``tier_size < standard_size``, it is downsampled to
    long edge ``tier_size`` (preserving aspect ratio) and then upsampled back to
    the exact dimensions of the standard image using the fixed interpolation
    filter ``resample``. When ``tier_size == standard_size``, the standard RGB
    image is returned directly without redundant resampling.

    Args:
        image: Input Pillow image.
        tier_size: Target degraded long-edge size in pixels
            (``1 <= tier_size <= standard_size``).
        standard_size: Standard reference long-edge size in pixels. Defaults to ``512``.
        resample: Fixed Pillow resampling filter. Defaults to ``BICUBIC``.

    Returns:
        Degraded ``"RGB"`` Pillow image whose dimensions match
        ``resize_long_edge(image, standard_size).size``.

    Raises:
        TypeError: If arguments have invalid types.
        ValueError: If ``tier_size < 1``, ``standard_size < 1``, or
            ``tier_size > standard_size``.
    """
    img = _require_pil_image(image)
    tier = _require_positive_int("tier_size", tier_size)
    standard = _require_positive_int("standard_size", standard_size)
    if tier > standard:
        raise ValueError(
            f"tier_size ({tier}) must be <= standard_size ({standard}) for degradation."
        )

    standard_img = resize_long_edge(img, standard, resample=resample)
    if tier == standard:
        return standard_img

    downsampled = resize_long_edge(standard_img, tier, resample=resample)
    return downsampled.resize(standard_img.size, resample=resample)


def encode_image_png(image: Image.Image) -> bytes:
    """Deterministically encode a Pillow image to RGB PNG bytes without metadata.

    Args:
        image: Input Pillow image.

    Returns:
        Canonical PNG-encoded byte string.
    """
    img = _require_pil_image(image)
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, format="PNG", compress_level=6, optimize=False)
    return buf.getvalue()


def image_sha256(image_or_bytes: Image.Image | bytes | bytearray | memoryview) -> str:
    """Compute a deterministic SHA-256 hex digest for an image or encoded bytes.

    When passed a :class:`PIL.Image.Image`, the image is canonically encoded via
    :func:`encode_image_png` before hashing so that
    ``image_sha256(img) == image_sha256(encode_image_png(img))``.

    Args:
        image_or_bytes: Pillow image or raw byte buffer.

    Returns:
        Lowercase 64-character hexadecimal SHA-256 digest.

    Raises:
        TypeError: If ``image_or_bytes`` is neither a Pillow image nor a bytes-like object.
    """
    if isinstance(image_or_bytes, Image.Image):
        payload = encode_image_png(image_or_bytes)
    elif isinstance(image_or_bytes, (bytes, bytearray, memoryview)):
        payload = bytes(image_or_bytes)
    else:
        raise TypeError(
            "image_or_bytes must be a PIL.Image.Image or bytes-like object, "
            f"got {type(image_or_bytes).__name__}."
        )
    return hashlib.sha256(payload).hexdigest()
