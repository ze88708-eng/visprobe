"""Unit tests for visprobe.clients.cache."""

from __future__ import annotations

import sqlite3
import tempfile
import unittest
from pathlib import Path

from visprobe.clients.cache import CacheKey, SQLiteCache


class TestSQLiteCache(unittest.TestCase):
    """Verify SQLiteCache key discrimination, round-tripping, and key hygiene."""

    def _base_key(self) -> CacheKey:
        return CacheKey(
            image_hash="img_hash_a",
            model_id="model-v1",
            prompt_hash="prompt_hash_1",
            decoding_params={"temperature": 0.0, "max_tokens": 16},
            preprocess_version="v1-bicubic-rgb-png",
        )

    def test_put_get_round_trip_preserves_true_false_and_none(self) -> None:
        with SQLiteCache(":memory:") as cache:
            k_true = self._base_key()
            k_false = CacheKey(
                image_hash="img_hash_b",
                model_id="model-v1",
                prompt_hash="prompt_hash_1",
                decoding_params={"temperature": 0.0, "max_tokens": 16},
                preprocess_version="v1-bicubic-rgb-png",
            )
            k_none = CacheKey(
                image_hash="img_hash_c",
                model_id="model-v1",
                prompt_hash="prompt_hash_1",
                decoding_params={"temperature": 0.0, "max_tokens": 16},
                preprocess_version="v1-bicubic-rgb-png",
            )

            self.assertIsNone(cache.get(k_true))
            cache.put(k_true, raw_text="Yes.", parsed=True)
            cache.put(k_false, raw_text="No.", parsed=False)
            cache.put(k_none, raw_text="I cannot tell.", parsed=None)

            e_true = cache.get(k_true)
            e_false = cache.get(k_false)
            e_none = cache.get(k_none)

            self.assertIsNotNone(e_true)
            self.assertIsNotNone(e_false)
            self.assertIsNotNone(e_none)
            assert e_true is not None and e_false is not None and e_none is not None

            self.assertEqual(e_true.raw_text, "Yes.")
            self.assertIs(e_true.parsed, True)
            self.assertTrue(e_true.created_at)

            self.assertEqual(e_false.raw_text, "No.")
            self.assertIs(e_false.parsed, False)

            # Invalid (None) must stay None, never coerced to False.
            self.assertEqual(e_none.raw_text, "I cannot tell.")
            self.assertIsNone(e_none.parsed)
            self.assertEqual(cache.count(), 3)

    def test_each_cache_key_dimension_distinguishes_entries(self) -> None:
        base = self._base_key()
        variants = {
            "image_hash": CacheKey(
                image_hash="img_hash_OTHER",
                model_id=base.model_id,
                prompt_hash=base.prompt_hash,
                decoding_params=base.decoding_params,
                preprocess_version=base.preprocess_version,
            ),
            "model_id": CacheKey(
                image_hash=base.image_hash,
                model_id="model-v2",
                prompt_hash=base.prompt_hash,
                decoding_params=base.decoding_params,
                preprocess_version=base.preprocess_version,
            ),
            "prompt_hash": CacheKey(
                image_hash=base.image_hash,
                model_id=base.model_id,
                prompt_hash="prompt_hash_OTHER",
                decoding_params=base.decoding_params,
                preprocess_version=base.preprocess_version,
            ),
            "decoding_params": CacheKey(
                image_hash=base.image_hash,
                model_id=base.model_id,
                prompt_hash=base.prompt_hash,
                decoding_params={"temperature": 0.2, "max_tokens": 16},
                preprocess_version=base.preprocess_version,
            ),
            "preprocess_version": CacheKey(
                image_hash=base.image_hash,
                model_id=base.model_id,
                prompt_hash=base.prompt_hash,
                decoding_params=base.decoding_params,
                preprocess_version="v2-lanczos",
            ),
        }

        with SQLiteCache(":memory:") as cache:
            cache.put(base, raw_text="Yes", parsed=True)
            for dim, alt_key in variants.items():
                with self.subTest(changed_dimension=dim):
                    self.assertNotEqual(base.digest(), alt_key.digest())
                    self.assertIsNone(cache.get(alt_key))

        # Equivalent decoding_params with different key order must produce identical digest.
        reordered = CacheKey(
            image_hash=base.image_hash,
            model_id=base.model_id,
            prompt_hash=base.prompt_hash,
            decoding_params={"max_tokens": 16, "temperature": 0.0},
            preprocess_version=base.preprocess_version,
        )
        self.assertEqual(base.digest(), reordered.digest())

    def test_persistence_across_reopen_and_no_api_key_column(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "nested" / "cache.sqlite"
            key = self._base_key()

            with SQLiteCache(db_file) as cache:
                cache.put(key, raw_text="No!", parsed=False, created_at="2026-01-01T00:00:00+00:00")

            with SQLiteCache(db_file) as reopened:
                entry = reopened.get(key)
                self.assertIsNotNone(entry)
                assert entry is not None
                self.assertEqual(entry.raw_text, "No!")
                self.assertIs(entry.parsed, False)
                self.assertEqual(entry.created_at, "2026-01-01T00:00:00+00:00")

            # Verify table schema contains no api_key column.
            conn = sqlite3.connect(str(db_file))
            try:
                cols = [row[1] for row in conn.execute("PRAGMA table_info(vlm_cache)")]
            finally:
                conn.close()
            self.assertNotIn("api_key", cols)
            self.assertNotIn("authorization", cols)

    def test_rejects_secret_keys_in_decoding_params(self) -> None:
        with self.assertRaises(ValueError):
            CacheKey(
                image_hash="h",
                model_id="m",
                prompt_hash="p",
                decoding_params={"api_key": "sk-secret"},
                preprocess_version="v1",
            )

    def test_deployment_id_isolates_same_model_and_legacy_v1_cache_entries(self) -> None:
        import hashlib
        import json

        base = self._base_key()
        key_a = CacheKey(
            deployment_id="openai-compatible:https://server-a.example.test/v1/chat/completions",
            image_hash=base.image_hash,
            model_id=base.model_id,
            prompt_hash=base.prompt_hash,
            decoding_params=base.decoding_params,
            preprocess_version=base.preprocess_version,
        )
        key_b = CacheKey(
            deployment_id="openai-compatible:https://server-b.example.test/v1/chat/completions",
            image_hash=base.image_hash,
            model_id=base.model_id,
            prompt_hash=base.prompt_hash,
            decoding_params=base.decoding_params,
            preprocess_version=base.preprocess_version,
        )
        self.assertNotEqual(key_a.digest(), key_b.digest())

        # Legacy v1 digest (5 fields without deployment_id/version) must never collide.
        legacy_payload = json.dumps(
            {
                "image_hash": base.image_hash,
                "model_id": base.model_id,
                "prompt_hash": base.prompt_hash,
                "decoding_json": base.canonical_decoding_json(),
                "preprocess_version": base.preprocess_version,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
        )
        legacy_digest = hashlib.sha256(legacy_payload.encode("utf-8")).hexdigest()
        self.assertNotEqual(base.digest(), legacy_digest)
        self.assertNotEqual(key_a.digest(), legacy_digest)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "legacy.sqlite"
            conn = sqlite3.connect(str(db_file))
            try:
                with conn:
                    conn.execute(
                        """
                        CREATE TABLE vlm_cache (
                            cache_key TEXT PRIMARY KEY,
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
                    conn.execute(
                        """
                        INSERT INTO vlm_cache (
                            cache_key, image_hash, model_id, prompt_hash,
                            decoding_json, preprocess_version, raw_text, parsed, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            legacy_digest,
                            base.image_hash,
                            base.model_id,
                            base.prompt_hash,
                            base.canonical_decoding_json(),
                            base.preprocess_version,
                            "Yes (legacy)",
                            1,
                            "2026-01-01T00:00:00+00:00",
                        ),
                    )
            finally:
                conn.close()

            with SQLiteCache(db_file) as cache:
                # Migrates cleanly and stays isolated from legacy entries.
                self.assertIsNone(cache.get(base))
                self.assertIsNone(cache.get(key_a))
                cache.put(key_a, raw_text="Yes", parsed=True)
                self.assertIsNotNone(cache.get(key_a))
                self.assertIsNone(cache.get(key_b))

        for bad_dep in (
            "",
            "   ",
            "https://user:pass@api.example.test/v1",
            "https://api.example.test/v1?api_key=abc",
            "sk-secret-key-12345",
        ):
            with self.subTest(bad_deployment_id=bad_dep):
                with self.assertRaises(ValueError):
                    CacheKey(
                        deployment_id=bad_dep,
                        image_hash="h",
                        model_id="m",
                        prompt_hash="p",
                        decoding_params={},
                        preprocess_version="v1",
                    )

    def test_put_rejects_sensitive_credential_material_in_raw_text(self) -> None:
        key = self._base_key()
        with SQLiteCache(":memory:") as cache:
            for leaked in (
                "Yes sk-live-secret-987654321",
                "Echo: Authorization: Bearer topsecretvalue123",
                "Bearer supersecrettoken99",
                "debug api_key=mysecretvalue",
            ):
                with self.subTest(raw_text=leaked):
                    with self.assertRaises(ValueError):
                        cache.put(key, raw_text=leaked, parsed=True)
            self.assertEqual(cache.count(), 0)

            # Redacted text is permitted and contains no secret.
            entry = cache.put(key, raw_text="Yes [REDACTED]", parsed=True)
            self.assertEqual(entry.raw_text, "Yes [REDACTED]")


if __name__ == "__main__":
    unittest.main()
