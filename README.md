# VisProbe

**Budgeted Visual Regression Auditing Agent** — an exact finite-population sequential testing engine with deterministic statistical and API-budget guardrails for auditing vision-language model (VLM) image compression and resolution degradation.

[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

> **SYNTHETIC Data Notice:** All empirical results, tables, and trajectory plots in `v0.1.0` come from **SYNTHETIC** procedurally generated frozen evaluation tables (`results/synthetic_baselines.json`) paired with **EXACT dynamic programming (DP)** bounds. They are **not** real VLM evaluation results.

---

## Problem

Image downsampling can reduce inference costs when deployed at lower input resolutions. VisProbe v0.1 isolates visual detail loss by restoring degraded images to the reference dimensions (`512px -> tier -> 512px`). Its synthetic experiments measure audit query efficiency, with token savings and latency left for live evaluation. However, deciding which compression tier (e.g., `256px`, `128px`, or `96px` vs. a `512px` standard reference) is safe to deploy runs into three practical pitfalls:

1. **Net accuracy hides regressions.** Comparing average accuracy `Acc(A) - Acc(B)` allows accidental recoveries (`A=0 -> B=1`) to cancel out newly broken items (`A=1 -> B=0`), because `Acc(A) - Acc(B) = R_harm - R_recovery`. A tier with 8% added regressions and 3% accidental recoveries looks like only a 5% drop in headline accuracy.
2. **Full-population audits are expensive.** Auditing 3 degradation tiers across `N = 400` items requires `1,600` API calls even when baseline-`A` responses are cached (`2,400` without caching).
3. **Ad-hoc early stopping breaks error control.** Peeking after every sample (`n = 1..200`) with an uncorrected `alpha = 0.05` test inflates wrong-decision rates near the tolerance boundary — reaching **11.7%** observed error at `K = 20` (`5.0%`) in our synthetic stress test, more than double the nominal 5.0% ceiling.

VisProbe enforces an explicit **added-regression red line** (default `R_harm <= 5%`, i.e., `K <= floor(0.05 * N)`) under a hard API call ceiling and a global family-wise decision-error ceiling (`alpha <= 0.05`).

---

## Key Idea

VisProbe does not claim new statistical theorems, a first-of-its-kind sequential test, or SOTA VLM performance. Its contribution is **problem formulation, deterministic statistical/operational guardrails, and end-to-end integration** built around five design choices:

- **Paired added-regression metric (`R_harm`):** Evaluate each sampled item under both standard input `A` and degraded input `B`, track the full 2×2 transition matrix (`1->1`, `1->0`, `0->1`, `0->0`), and test the finite-population harm count `K = #{i : A_i = 1, B_i = 0}` directly against `K_accept_max = floor(tolerance * N)`.
- **Exact finite-population hypergeometric sequential tests:** Sample without replacement along a seed-locked permutation at pre-specified checkpoints (default `[100, 150, 200]`) and evaluate exact hypergeometric boundary p-values (with exact rational `Fraction` tie-breaking near thresholds) — no asymptotic normal approximation and no peeking inflation.
- **Pre-allocated global alpha ledger (`TierAlphaLedger`):** Allocate `global_alpha = 0.05` across every `(tier, checkpoint)` cell before sampling begins. Atomic checkpoint evaluation + exact rational ledger accounting prevents duplicate testing and alpha overspend, keeping global family-wise error `<= 0.05` via the union bound.
- **`INCONCLUSIVE` as a first-class verdict:** When evidence near the tolerance boundary is ambiguous or API call budget runs out before a tier can be resolved, VisProbe outputs `INCONCLUSIVE` instead of guessing; in live audits, a pre-specified parse-quality gate also blocks `PASS` and downgrades it to `INCONCLUSIVE` (while `FAIL` remains possible because unparseable outputs are scored as incorrect).
- **Guarded agent orchestration (cannot alter verdicts):** Any scheduling policy (`RulePolicy`, `ScriptedAgentPolicy`, or OpenAI-compatible `LLMAuditPolicy`) operates strictly through 6 schema-validated tools. The deterministic `AuditSession` owns the sampling permutation, `BudgetGuard`, baseline-`A` cache, `TierAlphaLedger`, and immutable `PASS / FAIL / INCONCLUSIVE` verdicts — the agent only orchestrates exploration order and writes qualitative summary notes.

---

## Visual Summary (`SYNTHETIC` Replay + `EXACT DP` Bounds)

### 1. Naive Peeking Error Inflation vs. Exact Guardrails

![Decision Error Rate: Naive Peeking Inflation vs. Exact Guardrails](assets/naive_vs_sequential.png)

*Figure 1 (`SYNTHETIC` 1,000 permutations per `K` + `EXACT DP`, `N = 400`, tolerance `5%`, boundary `K = 20/21`). Uncorrected step-by-step peeking (`n = 1..200`, `alpha = 0.05`) reaches an observed **11.7%** decision error rate at `K = 20` (`5.00%`), violating the 5.0% nominal ceiling. Exact guarded procedures remain strictly below 5.0% everywhere (exact DP peaks: Fixed-N `1.82%` at `K = 20`, Single-Tier Group Sequential `1.47%` at `K = 21`, Multi-Tier Core share `0.67%` at `K = 20`).*

### 2. Exact Finite-Population Operating Curves

![Exact Finite-Population Operating Curves](assets/decision_probabilities.png)

*Figure 2 (`EXACT DP` across all `K = 0..400`, zoomed to `0%–15%`; for `K > 60`, `min P(FAIL) >= 0.9999`). Exact `P(PASS)`, `P(FAIL)`, and `P(INCONCLUSIVE)` for Single-Tier Sequential (`alpha = 0.050`, max exact error `0.0147`) and Multi-Tier Alpha Split (`Global FWER <= 0.050`; Core `128px` max exact error `0.0067`, Outer `256px/96px` `0.0032`). Near the `5%` tolerance boundary, the test deliberately trades conclusiveness for safety (peak `P(INCONCLUSIVE)`: `0.969` single-tier, `0.986` Core `128px`, `0.993` Outer `256px/96px`).*

### 3. Sample-Size & Query-Budget Efficiency

![Sample-Size and Query-Budget Efficiency](assets/expected_sample_size.png)

*Figure 3. Left (`EXACT DP` per tier, `N = 400`, `checkpoints = [100, 150, 200]`): exact expected stopping sample size `E[N_stop]` drops well below `n = 200` when the true regression rate is clearly safe or clearly unsafe. Right (`SYNTHETIC` 3-tier frozen replay across 500 seeds; `256px = 1%`, `128px = 3%`, `96px = 8%`; multi-tier call budget `600`, shared baseline-`A` cache): mean and P90 total API calls across all 6 baselines. `*Naive Peeking` is uncorrected (observed 3-tier FWER `1.6%`).*

### 4. Guarded Multi-Tier Agent Audit Trajectory

![Guarded Multi-Tier Agent Audit Trajectory](assets/agent_trajectory.png)

*Figure 4 (`SYNTHETIC` 3-tier frozen pool, `N = 400`, `seed = 42`, `RulePolicy`, hard call budget `600`). Left: per-tier checkpoint trajectory showing `256px -> PASS` (`n = 200, k = 4`), `128px -> INCONCLUSIVE` (`n = 200, k = 7`), and `96px -> INCONCLUSIVE` (`budget_exhausted_unvisited`). Right: step-by-step uncached API calls (`600/600`), free baseline-`A` cache hits (`220`), and cumulative global alpha spent (`0.03750/0.050`). All verdicts are written exclusively by the deterministic hypergeometric engine.*

---

## Results (`SYNTHETIC` Benchmarks)

> **Provenance & Scope:** Every empirical figure below is loaded directly from [`results/synthetic_baselines.json`](results/synthetic_baselines.json) (`data_source: "SYNTHETIC"`). The frozen synthetic pool (`N = 400`, `demo_generation_seed = 42`, `Acc(A) = 0.85`) has preset true regression / recovery rates of `256px`: `1.0%` (`K = 4`, acceptable) / `0.5%`, `128px`: `3.0%` (`K = 12`, acceptable) / `1.5%`, and `96px`: `8.0%` (`K = 32`, unacceptable) / `3.0%`, with tolerance `5.0%` (`K_accept_max = 20`), checkpoints `[100, 150, 200]`, and `global_alpha = 0.05`. Offline multi-seed replay measures **sampling-order variability over one fixed frozen population**, not independent live VLM runs.

### Multi-Tier 3-Level Baseline Comparison (`SYNTHETIC`, 500 seeds)

| Method | Error Control Scope | Mean Calls (A-Cache) | P90 Calls (A-Cache) | Mean Calls (No Cache) | Mean Total `n` | Observed 3-Tier FWER | `256px` PASS / INC (`mean n`) | `128px` PASS / INC (`mean n`) | `96px` FAIL / INC (`mean n`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Full Census** | Exact truth reference | 1600.0 | 1600.0 | 2400.0 | 1200.0 | 0.000 | 1.000 / 0.000 (400.0) | 1.000 / 0.000 (400.0) | 1.000 / 0.000 (400.0) |
| **Fixed-N Exact** (`n=200`) | Per-tier `alpha=0.05` | 800.0 | 800.0 | 1200.0 | 600.0 | 0.000 | 1.000 / 0.000 (200.0) | 0.364 / 0.636 (200.0) | 0.748 / 0.252 (200.0) |
| **Single-Tier Group Sequential** | Per-tier `alpha=0.05` | 707.1 | 750.0 | 1014.6 | 507.3 | 0.000 | 1.000 / 0.000 (141.2) | 0.376 / 0.624 (193.5) | 0.634 / 0.366 (172.6) |
| **Rule-Policy Multi-Tier** (`budget=600`) | Global FWER `<=0.05` | 575.2 | 600.0 | 774.0 | 377.0 | 0.000 | 1.000 / 0.000 (174.2) | 0.172 / 0.828 (197.0) | 0.000 / 1.000 (5.8) |
| **Scripted-Agent Multi-Tier** (`budget=600`) | Global FWER `<=0.05` | 580.2 | 600.0 | 780.6 | 380.3 | 0.000 | 0.828 / 0.172 (149.4) | 0.172 / 0.828 (197.0) | 0.028 / 0.972 (33.9) |
| **Naive Peeking\*** (`n=1..200`) | **Uncorrected** `alpha=0.05` | 526.4 | 644.2 | 695.6 | 347.8 | **0.016** | 1.000 / 0.000 (87.1) | 0.554 / 0.432 (156.2)† | 0.846 / 0.152 (104.5)† |

*\*Naive Peeking does not control the nominal error ceiling. †In the 3-tier pool, Naive Peeking commits 7 false-FAIL errors on `128px` (`0.014`) and 1 false-PASS error on `96px` (`0.002`), yielding an observed 3-tier FWER of `0.016` across 500 seeds even away from the `5%` boundary. An observed FWER of `0.000` over 500 seeds means zero errors were observed in this sweep, not that the true error probability is zero. Both guarded multi-tier policies incur **0 guardrail rejections** across all 500 seeds (mean global alpha spent: `0.03386` for Rule-Policy and `0.03456` for Scripted-Agent).*

### Boundary Stress Suite (`SYNTHETIC` 1,000 seeds/K + `EXACT DP`, `N = 400`, boundary `K = 20/21`)

| True `K` (`K/N`) | Truth | Naive Peeking Empirical Err | Fixed-N Exact DP Err | Single-Tier Seq Exact DP Err (Emp) | Multi-Tier Core (`alpha=0.025`) DP Err | Multi-Tier Outer (`alpha=0.0125`) DP Err |
| :---: | :---: | ---: | ---: | :---: | ---: | ---: |
| 16 (`4.00%`) | Acceptable | 3.90% | 0.02% | 0.02% (0.00%) | 0.01% | 0.00% |
| 18 (`4.50%`) | Acceptable | **7.00%** | 0.32% | 0.17% (0.20%) | 0.10% | 0.03% |
| 19 (`4.75%`) | Acceptable | **9.10%** | 0.83% | 0.40% (0.30%) | 0.28% | 0.07% |
| 20 (`5.00%`) | Acceptable | **11.70%** (peak) | **1.82%** (peak) | 0.86% (1.10%) | **0.67%** (peak) | 0.19% |
| 21 (`5.25%`) | Unacceptable | **6.30%** | 1.14% | **1.47%** (peak; 1.00%) | 0.49% | **0.32%** (peak) |
| 22 (`5.50%`) | Unacceptable | 4.50% | 0.70% | 0.95% (0.70%) | 0.32% | 0.19% |

### Honest Assessment: Rule Policy vs. Scripted Agent

On fixed, pre-specified degradation tiers under identical statistical guardrails and budgets, **`Rule-Policy Multi-Tier` (`575.2` mean calls, `0.000` observed FWER) and `Scripted-Agent Multi-Tier` (`580.2` mean calls, `0.000` observed FWER) effectively tie on query efficiency and observed error control** (0 observed errors across 500 synthetic seeds under the theoretical `FWER <= 0.05` guarantee). Both execute the exact same per-checkpoint hypergeometric test rules and global alpha ledger; however, under a tight `600`-call budget, their overall decision capability across tiers differs strictly due to tier prioritization order (mild-to-aggressive vs. middle-out), trading `256px` PASS rate (`1.000` vs. `0.828`) against `96px` FAIL rate (`0.000` vs. `0.028`), while leaving `96px` mostly `INCONCLUSIVE` (`1.000` vs. `0.972`) and `128px` mostly `INCONCLUSIVE` (`0.828` for both). When budget is large enough to cover all tiers, both converge to identical verdicts. The value of the guarded agent interface is flexible orchestration, structured tool transcripts, regression inspection, and qualitative reporting without risking statistical validity.

---

## Quickstart

### 1. Installation

Requires Python 3.11 or 3.12.

```bash
pip install -e .
```

For development and running `pytest`:

```bash
pip install -e ".[dev]"
```

*(If installing in an offline environment where dependencies are already pre-installed, add `--no-build-isolation`.)*

### 2. Offline Zero-API-Key Commands (`SYNTHETIC` Data)

```bash
# Inspect all CLI subcommands and options
visprobe --help

# Run single-tier sequential replay across all 3 SYNTHETIC demo tiers (seed=42)
visprobe demo --tier all --seed 42

# Replay a frozen JSONL/CSV evaluation table (bundled SYNTHETIC demo file)
visprobe replay --input examples/synthetic_demo.jsonl --tier 96px --seed 42

# Run the guarded multi-tier agent workflow (RulePolicy or ScriptedAgentPolicy)
visprobe agent-demo --seed 42 --policy rule
visprobe agent-demo --seed 42 --policy scripted

# Reproduce results/synthetic_baselines.json and all 4 figures in assets/
visprobe experiments --num-seeds 500 --boundary-seeds 1000
```

Every subcommand also supports `--json` for machine-readable output.

### 3. Live VLM Audit (`visprobe audit`)

Live audits query an OpenAI-compatible multimodal chat-completions endpoint with persistent SQLite caching (`.cache/visprobe_cache.sqlite`) and a hard `BudgetGuard`. Credentials **must** be supplied via environment variables and are never accepted in YAML config files or stored in cache/report outputs:

```bash
export VISPROBE_API_KEY="your-vlm-api-key"
export VISPROBE_BASE_URL="https://api.example.com/v1"
export VISPROBE_MODEL="your-vlm-model-id"

visprobe audit \
  --manifest path/to/pope_manifest.jsonl \
  --tier 128px \
  --config configs/example.yaml \
  --deduplicate-source-id
```

If you also use `LLMAuditPolicy` (`visprobe.agent.policies`) for LLM-driven tool orchestration, set its separate environment variables:

```bash
export VISPROBE_AGENT_API_KEY="your-agent-llm-api-key"
export VISPROBE_AGENT_BASE_URL="https://api.example.com/v1"
export VISPROBE_AGENT_MODEL="your-agent-llm-model-id"
```

See [`configs/example.yaml`](configs/example.yaml) and [`examples/README.md`](examples/README.md) for configuration and manifest schemas.

---

## How It Works

```mermaid
flowchart LR
    Policy["Agent Policy (RulePolicy / ScriptedAgentPolicy / LLMAuditPolicy)"]
    Tools["6 Guarded Tools (agent/tools.py)"]
    Session["AuditSession Engine (audit/session.py)"]
    Stats["Exact Hypergeometric & TierAlphaLedger (stats/)"]
    Budget["BudgetGuard & Baseline-A Cache (audit/budget.py, clients/cache.py)"]
    Data["Frozen Table or Live VLM + Pillow Degradation (datasets/, vision/, clients/vlm.py)"]
    Report["Immutable Report (PASS / FAIL / INCONCLUSIVE + Trajectory)"]

    Policy -->|"JSON tool calls"| Tools
    Tools -->|"Validated dispatch"| Session
    Session <--> Stats
    Session <--> Budget
    Session <--> Data
    Session -->|"Structured results / errors"| Policy
    Session --> Report
```

### Package Layout

| Module | Responsibility |
| :--- | :--- |
| `visprobe.stats.hypergeom` | Exact finite-population hypergeometric PMF/CDF/SF/upper-tail with degenerate-boundary handling and exact `Fraction` combinatorics. |
| `visprobe.stats.sequential` | Immutable `AuditConfig`, exact `evaluate_checkpoint`, and `TierAlphaLedger` with atomic evaluation + anti-overspend enforcement. |
| `visprobe.stats.operating` | Exact conditional-hypergeometric dynamic programming for `P(PASS)`, `P(FAIL)`, `P(INCONCLUSIVE)`, `P(error)`, and `E[N_stop]` across `K = 0..N`. |
| `visprobe.vision.degradation` | Deterministic Pillow RGB `512px -> tier -> 512px` `BICUBIC` degradation (`v1-bicubic-rgb-png`) and canonical PNG SHA-256 hashing. |
| `visprobe.datasets.pope` | Validated POPE-derived JSONL manifest loader (`item_id`, `source_id`, `image_path`, `question`, `label`) with optional `source_id` deduplication. |
| `visprobe.clients.vlm` / `cache` | Stdlib `urllib` OpenAI-compatible VLM client (retry + per-attempt budget + redirect/secret protection), strict Yes/No parser, and `SQLiteCache` (`CACHE_KEY_VERSION = 2`). |
| `visprobe.audit.budget` / `replay` / `live` / `session` | `BudgetGuard`, offline frozen replay, live single-tier runner (with data-quality gate), and the guarded multi-tier `AuditSession` state machine. |
| `visprobe.agent.tools` / `policies` / `runner` | 6 OpenAI-compatible tool JSON schemas, guarded dispatcher, `RulePolicy`, `ScriptedAgentPolicy`, `ScriptedPolicy`, `LLMAuditPolicy`, and transcript runner. |
| `visprobe.experiments.baselines` / `figures` | Multi-seed `SYNTHETIC` baseline suite (`results/synthetic_baselines.json`) and Agg matplotlib figure generator (`assets/*.png`). |

---

## Statistical Guarantee (Scope & Boundaries)

### What Is Guaranteed

For a **fixed finite evaluation population** of `N` items with deterministic paired outcomes `(a_i, b_i)` and true regression count `K = #{i : a_i = 1, b_i = 0}`:

- **Per-tier exactness:** Drawing items uniformly without replacement along a seed-locked permutation and evaluating only at pre-specified checkpoints `0 < n_0 < ... < n_{J-1} <= N` with one-sided thresholds `alpha_j / 2` guarantees:
  - False `FAIL` probability `<= sum_j alpha_j / 2` whenever `K <= K_accept_max = floor(tolerance * N)`, and
  - False `PASS` probability `<= sum_j alpha_j / 2` whenever `K >= K_accept_max + 1`.
- **Multi-tier global FWER:** Pre-allocating `sum_{m, j} alpha_{m, j} <= global_alpha` in `TierAlphaLedger` guarantees by the **union bound** that the family-wise decision-error probability across all tiers and checkpoints is at most `global_alpha` (in fact at most `global_alpha / 2` per true state because `PASS` and `FAIL` errors are mutually exclusive for any fixed tier), **without requiring statistical independence across tiers sharing the same item permutation**.

### Boundaries & Non-Guarantees

- **Fixed finite population only:** The guarantee applies to the audited finite pool `U` of size `N`; it does not certify unseen out-of-distribution datasets.
- **Pre-specified design only:** Checkpoints, tolerance, and alpha allocations must be fixed before inspecting data. Within a single session, `AuditConfig`, `TierAlphaLedger`, and `AuditSession` lock these parameters and block unscheduled peeking, duplicate checkpoint evaluation, or mid-run threshold changes; launching a separate run after inspecting results with altered thresholds is outside in-session enforcement and invalidates the bound.
- **Union-bound conservatism:** Splitting `global_alpha = 0.05` across 3 tiers × 3 checkpoints raises `P(INCONCLUSIVE)` when `K / N` is close to `tolerance` (e.g., `128px` at `3%` vs. `5%` threshold).
- **Early-stopped sample means are biased:** Observed regression rates `k / n` at early stopping are conditional on the stopping event and are **not unbiased point estimators** of `K / N`. `PASS` / `FAIL` verdicts depend solely on the exact boundary hypothesis tests.
- **Live VLM parse/drift risks:** Unparseable outputs (`parsed = None`) are never silently dropped; they are retained and scored as incorrect, and a pre-specified data-quality gate (`min_valid_parse_rate = 0.90` by default) downgrades `PASS` to `INCONCLUSIVE` if response validity is too low.

For full derivations, exact critical cutoffs, and all 14 boundary-suite rows, see the [Technical Report](docs/technical_report.md).

---

## Limitations

- **Synthetic validation only in `v0.1.0`:** No live VLM benchmark numbers are included yet; all experiments in `results/synthetic_baselines.json` use deterministic synthetic tables.
- **Binary Yes/No tasks only:** Current parsing and paired scoring target POPE-style binary visual questions; free-form VQA, OCR, and grounding tasks require task-specific graders.
- **Single degradation family:** Only deterministic aspect-preserving resolution downsampling + bicubic upsampling (`512px -> tier -> 512px`) is implemented so far.
- **Single-tier live runner vs. multi-tier frozen session:** `visprobe audit` runs live API audits one tier at a time, whereas multi-tier `AuditSession` orchestration currently operates over frozen paired tables (connecting live VLM queries directly into multi-tier `AuditSession` is on the roadmap).
- **Conservatism near the boundary:** Under `N = 400`, `n <= 200`, and 3-tier alpha splitting, tiers moderately below tolerance (such as `3%` vs. `5%`) frequently terminate `INCONCLUSIVE` unless `N` or checkpoint sample sizes are increased.

---

## Roadmap

- **Real VLM pilot on a POPE-derived subset:** Evaluate real VLMs on a locally constructed, `source_id`-deduplicated POPE subset (e.g., `N = 400`) and report real audit query efficiency—plus native lower-resolution token/latency savings when sending downsampled inputs directly—alongside paired `R_harm` and `R_recovery`.
- **Direct live-backend multi-tier `AuditSession`:** Wire `OpenAICompatibleClient` + `SQLiteCache` directly into `AuditSession` for live multi-tier agent runs with cross-tier baseline-`A` caching.
- **Additional compression transforms & spending presets:** Support JPEG quality tiers, token/patch-budget transforms, and configurable alpha-spending schedules (e.g., Pocock and O'Brien-Fleming shapes).
- **LLM agent evaluation:** Benchmark `LLMAuditPolicy` against `RulePolicy` on larger tier grids and simulated API fault / parse-degradation scenarios.

---

## Citation

VisProbe's local manifest schema is designed for manifests derived from **POPE** (Polling-based Object Probing Evaluation). VisProbe does **not** redistribute POPE annotations or MSCOCO images; please obtain them from the original authors under their respective licenses and cite:

```bibtex
@inproceedings{li-etal-2023-evaluating,
    title = "Evaluating Object Hallucination in Large Vision-Language Models",
    author = "Li, Yifan and Du, Yifan and Zhou, Kun and Wang, Jinpeng and Zhao, Wayne Xin and Wen, Ji-Rong",
    booktitle = "Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing",
    year = "2023",
    pages = "292--305",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2023.emnlp-main.20"
}
```

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 VisProbe contributors.
