"""Unit tests for visprobe.demo_data and examples/synthetic_demo.jsonl."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from visprobe.audit.replay import compute_paired_metrics, load_frozen
from visprobe.demo_data import (
    DEFAULT_DEMO_POPULATION,
    DEFAULT_DEMO_REGRESSION_RATES,
    DEFAULT_DEMO_SEED,
    SYNTHETIC_DATA_SOURCE,
    generate_synthetic_frozen_records,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_JSONL = REPO_ROOT / "examples" / "synthetic_demo.jsonl"


class TestDemoData(unittest.TestCase):
    """Verify deterministic synthetic dataset generation and committed demo file."""

    def test_generate_synthetic_records_is_deterministic_and_hits_exact_rates(self) -> None:
        recs_a = generate_synthetic_frozen_records()
        recs_b = generate_synthetic_frozen_records(
            population_size=DEFAULT_DEMO_POPULATION,
            seed=DEFAULT_DEMO_SEED,
        )
        self.assertEqual(recs_a, recs_b)
        self.assertEqual(len(recs_a), 400 * 3)

        by_tier: dict[str, list] = {}
        for rec in recs_a:
            self.assertTrue(rec.item_id.startswith("synthetic_item_"))
            by_tier.setdefault(rec.tier, []).append(rec)

        self.assertEqual(set(by_tier.keys()), {"256px", "128px", "96px"})

        # Exact target regression counts: 1% -> 4, 3% -> 12, 8% -> 32.
        for tier, expected_rate in DEFAULT_DEMO_REGRESSION_RATES.items():
            tier_recs = by_tier[tier]
            self.assertEqual(len(tier_recs), 400)
            metrics = compute_paired_metrics(tier_recs)
            self.assertAlmostEqual(metrics["regression_rate"], expected_rate, places=12)

        # Baseline a_correct must match identically across all three tiers per item_id.
        baseline_256 = {r.item_id: r.a_correct for r in by_tier["256px"]}
        baseline_128 = {r.item_id: r.a_correct for r in by_tier["128px"]}
        baseline_96 = {r.item_id: r.a_correct for r in by_tier["96px"]}
        self.assertEqual(baseline_256, baseline_128)
        self.assertEqual(baseline_256, baseline_96)

    def test_committed_examples_synthetic_demo_jsonl_matches_generator_and_is_labeled(self) -> None:
        self.assertTrue(DEMO_JSONL.exists(), f"Missing {DEMO_JSONL}")

        loaded = load_frozen(DEMO_JSONL)
        generated = generate_synthetic_frozen_records()
        self.assertEqual(loaded, generated)

        # Every JSON line must explicitly carry the SYNTHETIC marker.
        lines = [line for line in DEMO_JSONL.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(lines), 1200)
        for line in lines:
            obj = json.loads(line)
            self.assertEqual(obj.get("data_source"), SYNTHETIC_DATA_SOURCE)
            self.assertIn("SYNTHETIC", obj.get("synthetic_notice", ""))


if __name__ == "__main__":
    unittest.main()
