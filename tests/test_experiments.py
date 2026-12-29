"""Tests for synthetic baseline experiments, figure generation, and new CLI commands."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from matplotlib.figure import Figure

from visprobe.agent.policies import RulePolicy
from visprobe.agent.runner import run_agent
from visprobe.audit.session import AuditSession
from visprobe.cli import main
from visprobe.demo_data import generate_synthetic_frozen_records
from visprobe.experiments.baselines import run_synthetic_baselines
from visprobe.experiments.figures import (
    _build_agent_trajectory_figure,
    _build_decision_probabilities_figure,
    _build_expected_sample_size_figure,
    _build_naive_vs_sequential_figure,
    generate_all_figures,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _collect_figure_text(fig: Figure) -> str:
    """Extract all visible text labels (titles, legends, captions, annotations) from a Figure."""
    parts: list[str] = []
    if fig._suptitle is not None:
        parts.append(fig._suptitle.get_text())
    for txt in fig.texts:
        parts.append(txt.get_text())
    for ax in fig.axes:
        parts.append(ax.get_title())
        parts.append(ax.get_xlabel())
        parts.append(ax.get_ylabel())
        for txt in ax.texts:
            parts.append(txt.get_text())
        for tick in ax.get_xticklabels():
            parts.append(tick.get_text())
        for tick in ax.get_yticklabels():
            parts.append(tick.get_text())
        leg = ax.get_legend()
        if leg is not None:
            for txt in leg.get_texts():
                parts.append(txt.get_text())
    return "\n".join(p for p in parts if p)


class TestSyntheticBaselinesAndFigures(unittest.TestCase):
    """Verify baseline schema, Naive Peeking error inflation, figures, and CLI."""

    def test_synthetic_baselines_structure_and_json_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = Path(tmpdir) / "synthetic_baselines.json"
            results = run_synthetic_baselines(
                num_seeds=20,
                boundary_seeds=60,
                base_seed=0,
                output_path=out_json,
            )

            self.assertTrue(out_json.exists())
            reloaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(reloaded["data_source"], "SYNTHETIC")
            self.assertIn("SYNTHETIC", reloaded["synthetic_notice"])
            self.assertIn("honesty_note", reloaded)

            expected_methods = {
                "Full Census",
                "Fixed-N Exact",
                "Naive Peeking",
                "Single-Tier Group Sequential",
                "Rule-Policy Multi-Tier",
                "Scripted-Agent Multi-Tier",
            }
            methods = reloaded["multi_tier_baselines"]
            self.assertEqual(set(methods.keys()), expected_methods)

            for m_name, stats in methods.items():
                self.assertEqual(stats["num_seeds"], 20, msg=m_name)
                self.assertGreaterEqual(stats["mean_total_calls"], 0.0)
                self.assertGreaterEqual(stats["p90_total_calls"], 0.0)
                self.assertGreaterEqual(stats["family_wise_error_rate"], 0.0)
                self.assertLessEqual(stats["family_wise_error_rate"], 1.0)
                for tid in ("256px", "128px", "96px"):
                    t_stats = stats["per_tier"][tid]
                    rates = t_stats["decision_rates"]
                    self.assertAlmostEqual(
                        rates["PASS"] + rates["FAIL"] + rates["INCONCLUSIVE"],
                        1.0,
                        places=12,
                    )
                    self.assertGreaterEqual(t_stats["p90_n"], t_stats["min_n"])
                    self.assertLessEqual(t_stats["p90_n"], t_stats["max_n"])

            # Guarded multi-tier policies must respect hard call budget=600 and 0 rejections.
            for guarded in ("Rule-Policy Multi-Tier", "Scripted-Agent Multi-Tier"):
                self.assertLessEqual(methods[guarded]["p90_total_calls"], 600.0)
                self.assertEqual(methods[guarded]["total_guardrail_rejections"], 0)
                self.assertLessEqual(methods[guarded]["mean_global_alpha_spent"], 0.05 + 1e-12)

            # Boundary stress suite must verify exact DP error <= 0.05 and Naive Peeking inflation.
            stress = reloaded["boundary_stress_suite"]
            self.assertEqual(stress["data_source"], "SYNTHETIC")
            self.assertLessEqual(
                stress["summary"]["single_tier_sequential_max_exact_error"], 0.05
            )
            self.assertLessEqual(stress["summary"]["fixed_n_max_exact_error"], 0.05)
            self.assertGreater(stress["summary"]["naive_peeking_peak_error_rate"], 0.05)

            # Verify generate_all_figures creates all 4 valid PNG files in a temporary dir.
            fig_dir = Path(tmpdir) / "assets"
            fig_paths = generate_all_figures(
                output_dir=fig_dir,
                baseline_results=results,
                dpi=100,
            )
            expected_files = {
                "decision_probabilities": "decision_probabilities.png",
                "expected_sample_size": "expected_sample_size.png",
                "naive_vs_sequential": "naive_vs_sequential.png",
                "agent_trajectory": "agent_trajectory.png",
            }
            self.assertEqual(set(fig_paths.keys()), set(expected_files.keys()))
            for key, filename in expected_files.items():
                fp = Path(fig_paths[key])
                self.assertEqual(fp.name, filename)
                self.assertTrue(fp.exists(), msg=f"Missing figure {fp}")
                data = fp.read_bytes()
                self.assertGreater(len(data), 1000)
                self.assertTrue(data.startswith(PNG_MAGIC), msg=f"Invalid PNG header for {fp}")

    def test_cli_agent_demo_and_experiments_subcommands(self) -> None:
        # 1) agent-demo text & JSON
        out_text = io.StringIO()
        with redirect_stdout(out_text):
            code_t = main(["agent-demo", "--seed", "42"])
        self.assertEqual(code_t, 0)
        rendered = out_text.getvalue()
        self.assertIn("SYNTHETIC", rendered)
        self.assertIn("RulePolicy", rendered)
        self.assertIn("finalize_audit", rendered)

        out_json = io.StringIO()
        with redirect_stdout(out_json):
            code_j = main(["agent-demo", "--seed", "42", "--policy", "scripted", "--json"])
        self.assertEqual(code_j, 0)
        payload = json.loads(out_json.getvalue())
        self.assertEqual(payload["command"], "agent-demo")
        self.assertEqual(payload["data_source"], "SYNTHETIC")
        self.assertTrue(payload["finalized"])
        self.assertEqual(payload["guardrail_rejections"], 0)

        # 2) experiments into temp directory
        with tempfile.TemporaryDirectory() as tmpdir:
            res_path = Path(tmpdir) / "res" / "synthetic_baselines.json"
            assets_dir = Path(tmpdir) / "figs"
            exp_out = io.StringIO()
            with redirect_stdout(exp_out):
                code_e = main(
                    [
                        "experiments",
                        "--num-seeds",
                        "10",
                        "--boundary-seeds",
                        "20",
                        "--results-path",
                        str(res_path),
                        "--assets-dir",
                        str(assets_dir),
                        "--json",
                    ]
                )
            self.assertEqual(code_e, 0)
            exp_payload = json.loads(exp_out.getvalue())
            self.assertEqual(exp_payload["command"], "experiments")
            self.assertEqual(exp_payload["data_source"], "SYNTHETIC")
            self.assertTrue(res_path.exists())
            self.assertEqual(len(exp_payload["figures"]), 4)
            for fig_path in exp_payload["figures"].values():
                self.assertTrue(Path(fig_path).exists())

    def test_figures_reflect_non_default_budget_and_boundary_results(self) -> None:
        """Regression test for P2-1: figure text tracks actual parameters and observed results."""
        # Repro scenario: call_budget=400, boundary_seeds=1 -> Naive empirical peak is 0%.
        results = run_synthetic_baselines(
            num_seeds=5,
            boundary_seeds=1,
            base_seed=0,
            call_budget=400,
        )
        naive_peak = results["boundary_stress_suite"]["summary"]["naive_peeking_peak_error_rate"]
        self.assertEqual(naive_peak, 0.0)

        captured_figs: dict[str, Figure] = {}
        orig_save = __import__("visprobe.experiments.figures", fromlist=["_save_figure"])._save_figure

        def capturing_save(fig: Figure, output_path: Path, dpi: int = 200) -> Path:
            captured_figs[output_path.stem] = fig
            return orig_save(fig, output_path, dpi=dpi)

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("visprobe.experiments.figures._save_figure", side_effect=capturing_save):
                generate_all_figures(
                    output_dir=tmpdir,
                    baseline_results=results,
                    demo_seed=42,
                    dpi=100,
                )

        self.assertEqual(
            set(captured_figs.keys()),
            {
                "decision_probabilities",
                "expected_sample_size",
                "naive_vs_sequential",
                "agent_trajectory",
            },
        )

        # 1) expected_sample_size MUST show budget=400, NEVER hardcoded budget=600.
        ess_text = _collect_figure_text(captured_figs["expected_sample_size"])
        self.assertIn("budget=400", ess_text)
        self.assertNotIn("budget=600", ess_text)
        self.assertIn("5 seeds", ess_text)

        # 2) naive_vs_sequential MUST NOT claim error exceeds 5% when observed peak is 0.0%.
        nvs_text = _collect_figure_text(captured_figs["naive_vs_sequential"])
        self.assertIn("0.0%", nvs_text)
        self.assertIn("1 seed", nvs_text)
        self.assertNotIn("well above 5%", nvs_text)
        self.assertNotIn("exceeds 5.0%", nvs_text)
        self.assertIn("did not exceed 5.0%", nvs_text)
        self.assertIn("exact DP guarded peak", nvs_text)

        # 3) agent_trajectory MUST inherit call_budget=400 from baseline_results.
        traj_text = _collect_figure_text(captured_figs["agent_trajectory"])
        self.assertIn("/400", traj_text)
        self.assertIn("budget=400", traj_text)
        self.assertNotIn("Hard budget ceiling (600)", traj_text)

    def test_figures_track_custom_population_alphas_tiers_and_tail_probabilities(self) -> None:
        """Regression test for P2-1: no hardcoded alphas, tier names, tail claims, or sources."""
        # 1) decision_probabilities with custom N=200, checkpoints=[40, 80], custom alphas,
        # tolerance=0.10, and zoom_max_k=25 where P(FAIL) for K > 25 is far below 0.9999.
        dp_fig = _build_decision_probabilities_figure(
            population_size=200,
            checkpoints=[40, 80],
            single_tier_alphas=[0.04, 0.06],
            core_tier_alphas=[0.015, 0.025],
            outer_tier_alphas=[0.01, 0.02],
            tolerance=0.10,
            global_alpha=0.10,
            core_tier_label="Core medium",
            outer_tier_label="Outer mild/severe",
            zoom_max_k=25,
        )
        dp_text = _collect_figure_text(dp_fig)
        self.assertIn("N=200", dp_text)
        self.assertIn("checkpoints=[40, 80]", dp_text)
        self.assertIn("alpha=0.100", dp_text)
        self.assertIn("Global FWER <= 0.100", dp_text)
        self.assertIn("Core medium", dp_text)
        self.assertIn("Outer mild/severe", dp_text)
        self.assertIn("a=0.040", dp_text)
        self.assertIn("a=0.030", dp_text)
        self.assertIn("Tolerance 10%", dp_text)
        self.assertIn("min P(FAIL) =", dp_text)
        self.assertNotIn("0.9999", dp_text)
        self.assertNotIn("128px", dp_text)
        self.assertNotIn("256/96px", dp_text)
        self.assertNotIn("0.050", dp_text)
        self.assertNotIn("0.0125", dp_text)

        # 2) Non-default baseline run (N=200, checkpoints=[50, 80, 100], budget=320, tol=0.10)
        # verifies expected_sample_size, naive_vs_sequential, and agent_trajectory inherit all params.
        custom_res = run_synthetic_baselines(
            num_seeds=4,
            boundary_seeds=6,
            base_seed=0,
            population_size=200,
            demo_generation_seed=7,
            checkpoints=(50, 80, 100),
            single_tier_alphas=(0.01, 0.015, 0.025),
            multi_tier_alphas={
                "256px": (0.002, 0.003, 0.005),
                "128px": (0.006, 0.009, 0.015),
                "96px": (0.002, 0.003, 0.005),
            },
            tolerance=0.10,
            global_alpha=0.05,
            call_budget=320,
            health_check_size=10,
            boundary_k_values=(0, 10, 18, 20, 21, 24, 30),
        )
        ess_fig = _build_expected_sample_size_figure(baseline_results=custom_res)
        ess_text = _collect_figure_text(ess_fig)
        self.assertIn("N=200", ess_text)
        self.assertIn("(200/tier)", ess_text)
        self.assertIn("(100/tier)", ess_text)
        self.assertIn("budget=320", ess_text)
        self.assertIn("a=0.030", ess_text)
        self.assertIn("a=0.010", ess_text)
        self.assertNotIn("N=400", ess_text)
        self.assertNotIn("(400/tier)", ess_text)
        self.assertNotIn("budget=600", ess_text)

        nvs_fig = _build_naive_vs_sequential_figure(baseline_results=custom_res)
        nvs_text = _collect_figure_text(nvs_fig)
        self.assertIn("N=200", nvs_text)
        self.assertIn("every n=1..100", nvs_text)
        self.assertIn("n=100, EXACT DP", nvs_text)
        self.assertIn("tolerance=10%", nvs_text)
        self.assertIn("alpha=0.030", nvs_text)
        self.assertNotIn("n=1..200", nvs_text)
        self.assertNotIn("N=400", nvs_text)

        # agent_trajectory inherits N=200, checkpoints=[50,80,100], budget=320, hc=10, tol=10%.
        traj_fig = _build_agent_trajectory_figure(baseline_results=custom_res, seed=7)
        traj_text = _collect_figure_text(traj_fig)
        self.assertIn("N=200", traj_text)
        self.assertIn("budget=320", traj_text)
        self.assertIn("hc(10)", traj_text)
        self.assertIn("Tolerance threshold (10%)", traj_text)
        self.assertNotIn("N=400", traj_text)
        self.assertNotIn("budget=600", traj_text)

        # 3) External FROZEN run_result with custom tier names must not claim SYNTHETIC or 256px=1%.
        frozen_records = generate_synthetic_frozen_records(
            population_size=100,
            seed=3,
            tier_regression_rates={"mild": 0.02, "harsh": 0.14},
            tier_recovery_rates={"mild": 0.01, "harsh": 0.02},
        )
        frozen_session = AuditSession(
            frozen_records,
            tier_checkpoints=[40, 80],
            tier_alpha_allocations={"mild": [0.01, 0.015], "harsh": [0.01, 0.015]},
            tolerance=0.08,
            global_alpha=0.05,
            call_budget=250,
            seed=3,
            data_source="FROZEN",
            tier_order=("mild", "harsh"),
            health_check_sample_size=10,
        )
        frozen_run = run_agent(RulePolicy(health_check_size=10, inspect_limit=3), frozen_session)
        frozen_fig = _build_agent_trajectory_figure(run_result=frozen_run)
        frozen_text = _collect_figure_text(frozen_fig)
        self.assertIn("FROZEN", frozen_text)
        self.assertIn("2-tier pool", frozen_text)
        self.assertIn("mild=", frozen_text)
        self.assertIn("harsh=", frozen_text)
        self.assertIn("budget=250", frozen_text)
        self.assertNotIn("SYNTHETIC", frozen_text)
        self.assertNotIn("256px=1%", frozen_text)
        self.assertNotIn("3-tier", frozen_text)


if __name__ == "__main__":
    unittest.main()
