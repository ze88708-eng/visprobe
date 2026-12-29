"""Unit tests for visprobe.vision.degradation."""

from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from visprobe.vision.degradation import (
    degrade,
    encode_image_png,
    image_sha256,
    parse_tier_size,
    resize_long_edge,
)


def _make_textured_image(width: int, height: int) -> Image.Image:
    """Create a deterministic high-frequency RGB test image."""
    xs = np.arange(width, dtype=np.int32)[None, :]
    ys = np.arange(height, dtype=np.int32)[:, None]
    r = ((xs * 7 + ys * 3) % 256).astype(np.uint8)
    g = (((xs ^ ys) * 11) % 256).astype(np.uint8)
    b = ((xs * 5 + ys * 13) % 256).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    return Image.fromarray(arr, mode="RGB")


class TestDegradation(unittest.TestCase):
    """Verify resize dimensions, aspect ratio preservation, and determinism."""

    def test_resize_long_edge_preserves_aspect_ratio_and_rgb_mode(self) -> None:
        landscape = _make_textured_image(640, 480)
        out_l = resize_long_edge(landscape, 256)
        self.assertEqual(out_l.size, (256, 192))
        self.assertEqual(out_l.mode, "RGB")

        portrait = _make_textured_image(480, 640)
        out_p = resize_long_edge(portrait, 128)
        self.assertEqual(out_p.size, (96, 128))
        self.assertEqual(out_p.mode, "RGB")

        square = _make_textured_image(300, 300)
        out_s = resize_long_edge(square, 512)
        self.assertEqual(out_s.size, (512, 512))

        # Extreme aspect ratio must clamp short edge to >= 1 pixel.
        thin = Image.new("RGB", (1000, 1), color=(10, 20, 30))
        out_thin = resize_long_edge(thin, 64)
        self.assertEqual(out_thin.size, (64, 1))

        # Non-RGB modes normalize cleanly to RGB.
        gray = Image.new("L", (200, 100), color=120)
        out_gray = resize_long_edge(gray, 100)
        self.assertEqual(out_gray.size, (100, 50))
        self.assertEqual(out_gray.mode, "RGB")

        rgba = Image.new("RGBA", (100, 200), color=(10, 20, 30, 128))
        out_rgba = resize_long_edge(rgba, 64)
        self.assertEqual(out_rgba.size, (32, 64))
        self.assertEqual(out_rgba.mode, "RGB")

    def test_degrade_restores_exact_standard_dimensions_even_for_odd_ratios(self) -> None:
        # 640x427 has 512x342 at standard_size=512; downsampling to 96px gives 96x64.
        # Restoring must match exact standard_img.size (512, 342), not drift to (512, 341).
        img = _make_textured_image(640, 427)
        std = resize_long_edge(img, 512)
        self.assertEqual(std.size, (512, 342))

        for tier in (512, 256, 128, 96):
            with self.subTest(tier=tier):
                deg = degrade(img, tier_size=tier, standard_size=512)
                self.assertEqual(deg.size, std.size)
                self.assertEqual(max(deg.size), 512)
                self.assertEqual(deg.mode, "RGB")

        # tier_size == standard_size must match resize_long_edge byte-for-byte.
        deg_512 = degrade(img, tier_size=512, standard_size=512)
        self.assertEqual(image_sha256(deg_512), image_sha256(std))

    def test_degradation_and_sha256_are_deterministic_and_tier_distinct(self) -> None:
        img1 = _make_textured_image(640, 480)
        img2 = _make_textured_image(640, 480)

        deg_128_a = degrade(img1, 128, standard_size=512)
        deg_128_b = degrade(img2, 128, standard_size=512)
        self.assertEqual(deg_128_a.tobytes(), deg_128_b.tobytes())
        self.assertEqual(image_sha256(deg_128_a), image_sha256(deg_128_b))
        self.assertEqual(image_sha256(deg_128_a), image_sha256(encode_image_png(deg_128_a)))

        hashes = {
            tier: image_sha256(degrade(img1, tier, standard_size=512))
            for tier in (512, 256, 128, 96)
        }
        self.assertEqual(len(set(hashes.values())), 4)
        for digest in hashes.values():
            self.assertEqual(len(digest), 64)

    def test_validation_errors(self) -> None:
        img = _make_textured_image(100, 100)
        with self.assertRaises(ValueError):
            resize_long_edge(img, 0)
        with self.assertRaises(TypeError):
            resize_long_edge(img, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            degrade(img, tier_size=600, standard_size=512)
        with self.assertRaises(ValueError):
            degrade(img, tier_size=0, standard_size=512)
        with self.assertRaises(TypeError):
            image_sha256("not-an-image")  # type: ignore[arg-type]

    def test_parse_tier_size(self) -> None:
        self.assertEqual(parse_tier_size("256px"), 256)
        self.assertEqual(parse_tier_size(" 128PX "), 128)
        self.assertEqual(parse_tier_size("96"), 96)
        self.assertEqual(parse_tier_size(64), 64)
        with self.assertRaises(ValueError):
            parse_tier_size("0px")
        with self.assertRaises(ValueError):
            parse_tier_size("medium")
        with self.assertRaises(TypeError):
            parse_tier_size(True)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
