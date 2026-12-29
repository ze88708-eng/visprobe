# VisProbe Technical Report: Budgeted Visual Regression Auditing with Exact Finite-Population Sequential Tests

**Version:** `0.1.0`  
**Provenance Notice:** All empirical experiments reported in this document use **SYNTHETIC** procedurally generated frozen evaluation tables (`results/synthetic_baselines.json`) paired with **EXACT dynamic programming (DP)** operating-characteristic calculations. They are **not** real vision-language model (VLM) evaluation results.

---

## 1. Executive Summary & Positioning

Image downsampling can reduce inference costs when deployed at lower input resolutions, while risking visual perception regressions on fine-grained details. VisProbe v0.1 isolates visual detail loss by restoring degraded images to the reference dimensions (`512px -> tier -> 512px`); its synthetic experiments measure audit query efficiency, with vision token savings and latency left for live evaluation. Standard evaluation practices either (a) exhaust a full benchmark across every candidate tier, (b) summarize quality with net accuracy drop (`Acc(A) - Acc(B)`), which conceals newly broken items behind accidental recoveries, or (c) monitor samples continuously with uncorrected peeking, which inflates wrong-decision probabilities beyond nominal error ceilings.

**VisProbe** is a **Budgeted Visual Regression Auditing Agent** that combines:

1. **Paired added-regression measurement (`R_harm`)** via the full 2×2 transition matrix between a standard reference input `A` and a degraded candidate input `B`.
2. **Exact finite-population hypergeometric group sequential testing** at pre-specified sample-size checkpoints with rational tie-breaking.
3. **A pre-allocated global alpha ledger (`TierAlphaLedger`)** enforcing family-wise error rate (`FWER <= global_alpha`) across multiple degradation tiers via the union bound.
4. **`INCONCLUSIVE` as a first-class verdict** whenever evidence near the tolerance boundary or remaining API call budget does not justify a conclusive `PASS` or `FAIL`, and (in live audits) whenever response parse quality falls below the pre-specified gate (which blocks `PASS` and downgrades it to `INCONCLUSIVE`, while still permitting `FAIL`).
5. **Guarded agent orchestration (`AuditSession`)** exposing exactly 6 JSON-schema-validated tools so rule-based, scripted, or LLM policies can choose exploration order and summarize failures without ever altering statistical thresholds, sampling order, budgets, or verdicts.

**Scope of contribution:** VisProbe does **not** claim new statistical theorems, a first-of-its-kind sequential procedure, or state-of-the-art model performance. Its contribution is **problem formulation, deterministic statistical/operational guardrails, and end-to-end systems integration** for budgeted visual regression auditing.

---

## 2. Problem Formulation & Paired Metrics

Let $U = \{1, 2, \dots, N\}$ be a fixed finite evaluation population of $N \ge 1$ binary visual question-answering items (e.g., deduplicated POPE-derived Yes/No items). For a reference representation $A$ (default long edge `512px`) and a candidate degradation tier $m$ producing representation $B^{(m)}$ (e.g., `256px`, `128px`, or `96px` downsampled and restored to `512px`), let deterministic binary correctness indicators be:

$$a_i \in \{0, 1\}, \qquad b_i^{(m)} \in \{0, 1\}, \qquad i \in \{1, \dots, N\}.$$

Over any set of $n$ evaluated items (or the full population $N$), the paired outcomes form a 2×2 transition matrix:

| | $B = 1$ (Correct) | $B = 0$ (Wrong) |
| :--- | :---: | :---: |
| **$A = 1$ (Correct)** | $n_{11}$ (`a1_b1_both_correct`) | $n_{10}$ (`a1_b0_regression`, harm) |
| **$A = 0$ (Wrong)** | $n_{01}$ (`a0_b1_recovery`, recovery) | $n_{00}$ (`a0_b0_both_wrong`) |

Define the observed accuracy, added regression rate, and accidental recovery rate:

$$\operatorname{Acc}(A) = \frac{n_{11} + n_{10}}{n}, \qquad \operatorname{Acc}(B) = \frac{n_{11} + n_{01}}{n}, \qquad R_{\text{harm}} = \frac{n_{10}}{n}, \qquad R_{\text{recovery}} = \frac{n_{01}}{n}.$$

These satisfy the exact accounting identity:

$$\operatorname{Acc}(A) - \operatorname{Acc}(B) = R_{\text{harm}} - R_{\text{recovery}}.$$

Consequently, net accuracy drop systematically understates added harm whenever $R_{\text{recovery}} > 0$. VisProbe therefore defines its target population parameter directly as the finite-population regression count:

$$K^{(m)} = \sum_{i=1}^{N} \mathbb{I}\!\left(a_i = 1 \land b_i^{(m)} = 0\right) \in \{0, 1, \dots, N\}.$$

Given a pre-specified maximum acceptable regression rate $\tau \in [0, 1)$ (default $\tau = 0.05$), VisProbe freezes the integer acceptability boundary using exact decimal-rational arithmetic (`fractions.Fraction(str(tolerance))`):

$$K_{\text{accept,max}} = \lfloor \tau \cdot N \rfloor, \qquad K_{\text{reject,min}} = K_{\text{accept,max}} + 1.$$

For the default $N = 400$ and $\tau = 0.05$, $K_{\text{accept,max}} = 20$ (`5.00%`) and $K_{\text{reject,min}} = 21$ (`5.25%`). A tier is **acceptable** iff $K^{(m)} \le K_{\text{accept,max}}$ and **unacceptable** iff $K^{(m)} \ge K_{\text{reject,min}}$.

---

## 3. Statistical Methodology

### 3.1 Exact Finite-Population Hypergeometric Model

When $n$ items are sampled uniformly **without replacement** from the fixed population $U$ of size $N$ containing $K$ regressions, the observed regression count $X_n$ follows the exact hypergeometric distribution $\operatorname{Hypergeom}(N, K, n)$:

$$\mathbb{P}_K(X_n = k) = \frac{\binom{K}{k}\binom{N - K}{n - k}}{\binom{N}{n}}, \qquad k \in [\max(0,\, n - (N - K)),\; \min(n, K)].$$

Degenerate boundaries ($K = 0$, $K = N$, $n = 0$, $n = N$, $N = 0$) and out-of-support queries are resolved explicitly in `visprobe.stats.hypergeom`. Inclusive upper tails $\mathbb{P}_K(X_n \ge k)$ are computed via the survival function $\operatorname{sf}(k - 1)$ rather than $1 - \operatorname{cdf}(k - 1)$ to prevent catastrophic cancellation.

### 3.2 Pre-Specified Group Sequential Boundary Test

For a single tier, `AuditConfig` freezes:
- Strictly increasing checkpoints $0 < n_0 < n_1 < \dots < n_{J-1} \le N$ (default `[100, 150, 200]`), and
- Strictly positive two-sided per-checkpoint alpha allocations $\alpha_0, \dots, \alpha_{J-1} \in (0, 1)$ with $\sum_{j=0}^{J-1} \alpha_j \le \alpha_{\text{tier}}$.

At checkpoint $j$ with sample size $n_j$ and observed count $k$, `evaluate_checkpoint` computes two exact boundary p-values using symmetric one-sided significance threshold $\alpha_j / 2$:

$$p_{\text{pass}}(n_j, k) = \mathbb{P}_{K = K_{\text{accept,max}} + 1}(X_{n_j} \le k), \qquad p_{\text{fail}}(n_j, k) = \mathbb{P}_{K = K_{\text{accept,max}}}(X_{n_j} \ge k).$$

The decision rule at checkpoint $j$ is:

$$\text{Decision}_j(k) = \begin{cases} \texttt{PASS} & \text{if } p_{\text{pass}}(n_j, k) \le \alpha_j / 2, \\ \texttt{FAIL} & \text{if } p_{\text{fail}}(n_j, k) \le \alpha_j / 2, \\ \texttt{INCONCLUSIVE} & \text{if neither holds and } j = J - 1, \\ \texttt{CONTINUE} & \text{otherwise.} \end{cases}$$

**Key exactness properties:**

1. **Mutual exclusivity of `PASS` and `FAIL`:** By coupling, let $X' \sim \operatorname{Hypergeom}(N, K_{\text{accept,max}}, n_j)$ and form $X'' = X' + I \sim \operatorname{Hypergeom}(N, K_{\text{accept,max}} + 1, n_j)$ by marking one additional uniformly chosen unmarked item ($I \in \{0, 1\}$). Whenever $X' \le k - 1$, we have $X'' \le X' + 1 \le k$, so $\{X' \le k - 1\} \subseteq \{X'' \le k\}$. Because $\{X' \le k - 1\}$ and $\{X' \ge k\}$ are complementary events:
   $$p_{\text{pass}}(n_j, k) + p_{\text{fail}}(n_j, k) = \mathbb{P}(X'' \le k) + \mathbb{P}(X' \ge k) \ge \mathbb{P}(X' \le k - 1) + \mathbb{P}(X' \ge k) = 1.$$
   Since $\alpha_j < 1$ implies $\alpha_j / 2 + \alpha_j / 2 < 1$, `PASS` and `FAIL` can never trigger simultaneously.
2. **Boundary monotonicity (composite hypotheses):** Because $\operatorname{Hypergeom}(N, K, n)$ is stochastically increasing in $K$:
   - For any acceptable state $K \le K_{\text{accept,max}}$:
     $$\mathbb{P}_K(\text{false \texttt{FAIL} at } j) \le \mathbb{P}_{K_{\text{accept,max}}}(p_{\text{fail}}(n_j, X_{n_j}) \le \alpha_j / 2) \le \alpha_j / 2.$$
   - For any unacceptable state $K \ge K_{\text{accept,max}} + 1$:
     $$\mathbb{P}_K(\text{false \texttt{PASS} at } j) \le \mathbb{P}_{K_{\text{accept,max}} + 1}(p_{\text{pass}}(n_j, X_{n_j}) \le \alpha_j / 2) \le \alpha_j / 2.$$
3. **Exact rational tie-breaking:** Whenever a floating-point tail probability falls within `rel_tol = 1e-7` or `abs_tol = 1e-12` of $\alpha_j / 2$, `evaluate_checkpoint` recomputes the exact rational probability via `math.comb` (`hypergeom_cdf_exact` / `hypergeom_upper_tail_exact`) and compares against exact `Fraction(str(alpha_j)) / 2`, eliminating floating-point boundary drift.

### 3.3 Multi-Tier Global Alpha Ledger & Union Bound

When auditing $M$ tiers $m \in \{1, \dots, M\}$, `TierAlphaLedger` freezes all per-tier, per-checkpoint allocations $\{\alpha_{m, j}\}$ at initialization such that in exact rational arithmetic:

$$\sum_{m=1}^{M} \sum_{j=0}^{J_m - 1} \alpha_{m, j} \le \alpha_{\text{global}} \qquad (\text{default } \alpha_{\text{global}} = 0.05).$$

Every checkpoint test inside `AuditSession` passes through the unified entry point `TierAlphaLedger.evaluate_checkpoint`, guaranteeing that the threshold evaluated by the hypergeometric test matches the ledger entry identically and preventing duplicate checkpoint testing or overspend.

Let $E_m$ be the event that tier $m$ receives a wrong terminal decision (`FAIL` when $K^{(m)} \le K_{\text{accept,max}}$, or `PASS` when $K^{(m)} \ge K_{\text{accept,max}} + 1$). By the union bound across all tiers and checkpoints:

$$\text{FWER} = \mathbb{P}\!\left(\bigcup_{m=1}^{M} E_m\right) \le \sum_{m=1}^{M} \sum_{j=0}^{J_m - 1} \frac{\alpha_{m, j}}{2} \le \frac{\alpha_{\text{global}}}{2} < \alpha_{\text{global}}.$$

Crucially, **the union bound does not require independence across tiers or checkpoints**. Therefore, sharing a single seed-locked without-replacement permutation across all tiers preserves both exact marginal hypergeometric validity within every tier and the global family-wise error bound $\text{FWER} \le \alpha_{\text{global}}$ while enabling zero-cost baseline-`A` cache reuse across tiers.

### 3.4 Exact Dynamic Programming for Operating Characteristics

Because checkpoints are sequential without replacement, the cumulative regression count forms a Markov chain across checkpoints with exact conditional hypergeometric increments:

$$\Delta X_j \mid (X_{n_{j-1}} = k) \;\sim\; \operatorname{Hypergeom}\!\left(N - n_{j-1},\; K - k,\; n_j - n_{j-1}\right).$$

`visprobe.stats.operating` computes exact probabilities $\mathbb{P}_K(\texttt{PASS})$, $\mathbb{P}_K(\texttt{FAIL})$, $\mathbb{P}_K(\texttt{INCONCLUSIVE})$, $\mathbb{P}_K(\text{error})$, and exact expected stopping size $\mathbb{E}_K[N_{\text{stop}}]$ for any $K \in \{0, \dots, N\}$ by propagating only unstopped (`CONTINUE`) state mass forward from checkpoint $j - 1$ to $j$.

Table 1 lists the exact precomputed decision cutoffs and worst-case exact DP error bounds for the default $N = 400$, $\tau = 0.05$ ($K_{\text{accept,max}} = 20$) schedules.

**Table 1: Exact Critical Cutoffs and Worst-Case Operating Bounds (`EXACT DP`, `N = 400`, `tolerance = 5%`, `K_accept_max = 20`)**

| Design | Checkpoints & Alphas | `n = 100` (`PASS <=` / `FAIL >=`) | `n = 150` (`PASS <=` / `FAIL >=`) | `n = 200` (`PASS <=` / `FAIL >=`) | Max Exact Error (`K`) | Peak `P(INCONCLUSIVE)` (`K`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fixed-N Exact** (`alpha=0.05`) | `[200]`, `[0.050]` | — | — | `k <= 5` / `k >= 15` | `0.01824` (`K=20`) | `0.9635` (`K=20`) |
| **Single-Tier Group Sequential** (`alpha=0.05`) | `[100,150,200]`, `[0.010,0.015,0.025]` | `k <= 0` / `k >= 11` | `k <= 2` / `k >= 14` | `k <= 5` / `k >= 16` | `0.01465` (`K=21`) | `0.9689` (`K=20`) |
| **Multi-Tier Core (`128px`, `alpha=0.025`)** | `[100,150,200]`, `[0.005,0.0075,0.0125]` | `k <= 0` / `k >= 12` | `k <= 1` / `k >= 14` | `k <= 4` / `k >= 16` | `0.00675` (`K=20`) | `0.9857` (`K=20`) |
| **Multi-Tier Outer (`256px/96px`, `alpha=0.0125`)** | `[100,150,200]`, `[0.0025,0.00375,0.00625]` | `none` / `k >= 12` | `k <= 1` / `k >= 15` | `k <= 4` / `k >= 17` | `0.00323` (`K=21`) | `0.9927` (`K=20`) |

*Note:* For Multi-Tier Outer (`256px`/`96px`) at `n = 100`, $\alpha_0 / 2 = 0.00125$; even $k = 0$ yields $\mathbb{P}_{K=21}(X_{100} = 0) > 0.00125$, so early `PASS` becomes reachable starting at `n = 150` (`k <= 1`), while early `FAIL` is reachable at `n = 100` (`k >= 12`).

---

## 4. System Architecture & Guarded Agent Protocol

### 4.1 Deterministic Visual Degradation & Live VLM Infrastructure

- **Image degradation (`visprobe.vision.degradation`):** Images are converted to `"RGB"`, resized to standard long edge `512px` using deterministic `PIL.Image.Resampling.BICUBIC`, downsampled to `tier_size` (preserving aspect ratio), and upsampled back to the exact `512px` standard dimensions (`preprocess_version = "v1-bicubic-rgb-png"`). Canonical PNG encoding (`compress_level=6, optimize=False`) feeds deterministic SHA-256 image hashing.
- **OpenAI-compatible VLM client (`visprobe.clients.vlm`):** Implemented on Python's stdlib `urllib.request` with environment-only credential loading (`VISPROBE_API_KEY`, `VISPROBE_BASE_URL`, `VISPROBE_MODEL`), per-HTTP-attempt `BudgetGuard` charging (including retries and same-origin redirects), cross-origin redirect blocking whenever `Authorization` is present, and secret scrubbing across exceptions, `repr`, and echoed response bodies.
- **Persistent SQLite cache (`visprobe.clients.cache`):** Versioned (`CACHE_KEY_VERSION = 2`) SHA-256 composite keys over `(deployment_id, image_hash, model_id, prompt_hash, canonical decoding_params JSON, preprocess_version)`. Rejects secret-like keys and sensitive response text; cache hits never charge `BudgetGuard`.
- **Invalid-parse handling & data-quality gate (`visprobe.audit.live`):** `parse_yes_no` returns `True`, `False`, or `None` (flagging ambiguous outputs such as `"Yes/No"`, `"Maybe"`, or empty strings). Unparseable responses are **retained without resampling** and scored as incorrect (`invalid_as_incorrect`). Because paired invalid responses `(A=0, B=0)` yield zero observed regressions and could otherwise trigger a spurious `PASS`, a pre-specified data-quality gate (`min_valid_parse_rate = 0.90` overall and per arm) blocks `PASS` and downgrades the verdict to `INCONCLUSIVE`.

### 4.2 Guarded Multi-Tier `AuditSession` & 6-Tool Boundary

`AuditSession` (`visprobe.audit.session`) exposes exactly 6 JSON-serializable tools dispatched through `visprobe.agent.tools.dispatch_tool` (`additionalProperties: false`, strict integer/non-bool validation, structured error payloads):

| Tool | Purpose | Key Guardrails Enforced |
| :--- | :--- | :--- |
| `get_audit_state()` | Read current budget, cache count, alpha ledger, health status, per-tier checkpoint status, and `can_finalize`. | Never exposes unsampled items, item IDs, or hidden population truth. |
| `run_health_check()` | Evaluate session-locked prefix of baseline `A` only (parse rate, baseline accuracy, jitter). | Runs at most once, strictly before any tier sampling begins; blocks sampling if `UNHEALTHY`; caches baseline-`A` calls for free reuse. |
| `sample_next_checkpoint(tier_id)` | Advance `tier_id` to its next pre-specified checkpoint along the seed-locked permutation. | Blocked if finalized, `UNHEALTHY`, tier decided, previous checkpoint unevaluated, checkpoints exhausted, or budget insufficient (atomic check). |
| `evaluate_checkpoint(tier_id)` | Run exact hypergeometric test & atomically spend pre-allocated alpha in `TierAlphaLedger`. | Blocked if unsampled, already evaluated, or decided; verdict written exclusively by engine. |
| `inspect_regressions(tier_id, limit)` | Return up to `limit` (`1..50`) observed `A=1 -> B=0` items strictly within `[:n_sampled]`. | Rejected when `n_sampled == 0`; unsampled records remain sealed. |
| `finalize_audit(summary_notes)` | Emit immutable structured report with verdicts, accounting, and trajectory. | Permitted only when no sampled checkpoint awaits evaluation AND (all tiers decided OR no undecided tier can afford its next checkpoint OR `UNHEALTHY`). `summary_notes` cannot alter verdicts. |

### 4.3 Scheduling Policies

- **`RulePolicy`:** Deterministic mild-to-aggressive baseline (`256px -> 128px -> 96px`), evaluating each tier to completion or budget exhaustion after an optional health check.
- **`ScriptedAgentPolicy`:** Deterministic middle-out branching policy — probes the middle tier (`128px`) first; if it passes, probes aggressive (`96px`) before confirming mild (`256px`), otherwise falls back to mild (`256px`) first.
- **`ScriptedPolicy`:** Executes a preset list of `PolicyAction` entries for unit tests and demos.
- **`LLMAuditPolicy`:** OpenAI-compatible chat-completions + tool-calling client (`VISPROBE_AGENT_API_KEY`, `VISPROBE_AGENT_BASE_URL`, `VISPROBE_AGENT_MODEL`) with bounded HTTP attempts, `max_steps` ceiling, cross-origin redirect blocking, credential scrubbing, and injectable mock transport for offline testing.

---

## 5. Experimental Design (`SYNTHETIC`)

All experiments in `visprobe.experiments.baselines` operate on deterministic **SYNTHETIC** frozen tables generated by `generate_synthetic_frozen_records`:

- **Population:** $N = 400$ synthetic items (`demo_generation_seed = 42`, domain-separated `SeedSequence([42, 0x56504445])`), shared baseline accuracy $\operatorname{Acc}(A) = 0.85$ (`340` baseline-correct, `60` baseline-wrong).
- **Preset 3-tier ground truth (`synthetic_population_truth`):**
  - `256px`: $K = 4$ (`1.0%` regression, acceptable), `0.5%` recovery (`2` items), $\operatorname{Acc}(B) = 0.845$.
  - `128px`: $K = 12$ (`3.0%` regression, acceptable), `1.5%` recovery (`6` items), $\operatorname{Acc}(B) = 0.835$.
  - `96px`: $K = 32$ (`8.0%` regression, unacceptable), `3.0%` recovery (`12` items), $\operatorname{Acc}(B) = 0.800$.
- **Tolerance & checkpoints:** $\tau = 0.05$ ($K_{\text{accept,max}} = 20$), checkpoints `[100, 150, 200]`, $\alpha_{\text{global}} = 0.05$.
- **Alpha schedules:**
  - Single-tier sequential: `[0.010, 0.015, 0.025]` per tier (sum `0.050` per tier; no cross-tier FWER adjustment).
  - Multi-tier global ledger: `256px: [0.0025, 0.00375, 0.00625]` (`0.0125`), `128px: [0.0050, 0.00750, 0.01250]` (`0.0250`), `96px: [0.0025, 0.00375, 0.00625]` (`0.0125`), grand total `0.0500`.
- **Multi-tier agent budget & health check:** Hard budget `600` uncached API calls, `health_check_size = 20` baseline-`A` items (cached and reused across tiers).
- **Seed sweeps:**
  - **3-tier baseline suite:** `500` seeds (`0..499`) across 6 methods: `Full Census`, `Fixed-N Exact`, `Naive Peeking` (uncorrected `n = 1..200`, `alpha = 0.05`), `Single-Tier Group Sequential`, `Rule-Policy Multi-Tier`, and `Scripted-Agent Multi-Tier`.
  - **Boundary stress suite:** `1,000` seeds (`0..999`) per $K$ across 14 population counts $K \in \{0, 4, 8, 12, 16, 18, 19, 20, 21, 22, 24, 28, 32, 40\}$, paired with exact DP evaluations for all guarded designs.

---

## 6. Results & Interpretation (`SYNTHETIC` + `EXACT DP`)

All numbers in Tables 2 and 3 match [`../results/synthetic_baselines.json`](../results/synthetic_baselines.json) verbatim.

### 6.1 Multi-Tier 3-Level Baselines (`SYNTHETIC`, 500 seeds)

**Table 2: 3-Tier Baseline Comparison (`N = 400`, `256px = 1%`, `128px = 3%`, `96px = 8%`, `budget = 600` for multi-tier policies)**

| Method | Mean Calls (A-Cache) | P90 Calls (A-Cache) | Mean Calls (No Cache) | Mean Total `n` | Observed 3-Tier FWER | `256px` (P / F / I, `mean n`) | `128px` (P / F / I, `mean n`) | `96px` (P / F / I, `mean n`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **Full Census** | 1600.0 | 1600.0 | 2400.0 | 1200.0 | 0.000 | 1.000 / 0.000 / 0.000 (`400.0`) | 1.000 / 0.000 / 0.000 (`400.0`) | 0.000 / 1.000 / 0.000 (`400.0`) |
| **Fixed-N Exact** (`n=200`) | 800.0 | 800.0 | 1200.0 | 600.0 | 0.000 | 1.000 / 0.000 / 0.000 (`200.0`) | 0.364 / 0.000 / 0.636 (`200.0`) | 0.000 / 0.748 / 0.252 (`200.0`) |
| **Single-Tier Group Sequential** | 707.1 | 750.0 | 1014.6 | 507.3 | 0.000 | 1.000 / 0.000 / 0.000 (`141.2`) | 0.376 / 0.000 / 0.624 (`193.5`) | 0.000 / 0.634 / 0.366 (`172.6`) |
| **Rule-Policy Multi-Tier** | 575.2 | 600.0 | 774.0 | 377.0 | 0.000 | 1.000 / 0.000 / 0.000 (`174.2`) | 0.172 / 0.000 / 0.828 (`197.0`) | 0.000 / 0.000 / 1.000 (`5.8`) |
| **Scripted-Agent Multi-Tier** | 580.2 | 600.0 | 780.6 | 380.3 | 0.000 | 0.828 / 0.000 / 0.172 (`149.4`) | 0.172 / 0.000 / 0.828 (`197.0`) | 0.000 / 0.028 / 0.972 (`33.9`) |
| **Naive Peeking** (uncorrected) | 526.4 | 644.2 | 695.6 | 347.8 | **0.016** | 1.000 / 0.000 / 0.000 (`87.1`) | 0.554 / **0.014** / 0.432 (`156.2`) | **0.002** / 0.846 / 0.152 (`104.5`) |

**Key findings:**

1. **Audit query reduction from caching + sequential stopping:** Relative to `Full Census` (`1,600` cached calls / `2,400` uncached), `Single-Tier Group Sequential` cuts mean cached calls by **55.8%** (`707.1`) with `0.000` observed FWER (zero errors observed across 500 synthetic seeds, not a zero true error probability); `Rule-Policy Multi-Tier` (`575.2`, `-64.1%`) and `Scripted-Agent Multi-Tier` (`580.2`, `-63.7%`) strictly obey the `600`-call cap (`P90 = 600.0`, `0` guardrail rejections, mean global alpha spent `0.03386` and `0.03456` respectively).
2. **Baseline-`A` cache impact:** Sharing the seed-locked permutation saves ~`200` uncached API calls per 3-tier run for the two budgeted multi-tier agent policies (`198.8` calls for Rule-Policy: `575.2` vs. `774.0`; `200.4` calls for Scripted-Agent: `580.2` vs. `780.6`), and `307.5` calls for Single-Tier Group Sequential (`707.1` vs. `1,014.6`).
3. **Cost of global FWER control + hard budget cap:** Splitting `global_alpha = 0.05` across 3 tiers tightens per-tier thresholds (`128px` PASS rate drops from `0.376` under per-tier `alpha = 0.05` to `0.172` under `alpha = 0.025`). Furthermore, under a `600`-call cap, evaluating two tiers up to `n = 200` consumes `200` baseline-`A` calls + `200 + 200` degraded-`B` calls = `600` calls, leaving `96px` unvisited (`INCONCLUSIVE`) unless an earlier tier stops early at `n = 100` or `n = 150`.
4. **Honest Rule vs. Agent comparison:** `Rule-Policy Multi-Tier` and `Scripted-Agent Multi-Tier` achieve nearly identical call usage (`575.2` vs. `580.2`, `15.854` vs. `16.066` mean steps) and identical `0.000` observed FWER across the 500 synthetic seeds (under the theoretical global `FWER <= 0.05` guarantee). Both execute the exact same per-checkpoint hypergeometric test rules and global alpha ledger; under a binding `600`-call ceiling, however, their overall per-tier decision capability differs strictly due to exploration priority (mild-to-aggressive vs. middle-out): `ScriptedAgentPolicy` evaluates `128px` first (`PASS` in `17.2%` of seeds) and then probes `96px` before `256px` on those seeds, trading `256px` confirmation (`1.000` vs. `0.828`) for `96px` rejection (`0.000` vs. `0.028`). When budget is sufficient to cover all tiers, both converge to identical verdicts.

### 6.2 Boundary Stress Suite (`SYNTHETIC` 1,000 seeds/K + `EXACT DP`)

**Table 3: Decision Error Rate and Mean/Expected Sample Size Across All 14 Stress-Test `K` Values (`N = 400`, boundary `K = 20/21`)**

| `K` (`K/N`) | Acceptable? | Naive Peeking Emp Err (`mean n`) | Fixed-N Exact DP Err (Emp) | Single-Tier Seq DP Err (Emp, `E[N]`) | Multi-Tier Core DP Err (`E[N]`) | Multi-Tier Outer DP Err (`E[N]`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 (`0.00%`) | Yes | 0.00% (`63.0`) | 0.00% (0.00%) | 0.00% (0.00%, `100.0`) | 0.00% (`100.0`) | 0.00% (`150.0`) |
| 4 (`1.00%`) | Yes | 0.00% (`87.1`) | 0.00% (0.00%) | 0.00% (0.00%, `141.5`) | 0.00% (`156.3`) | 0.00% (`174.1`) |
| 8 (`2.00%`) | Yes | 0.30% (`120.7`) | 0.00% (0.00%) | 0.00% (0.00%, `176.1`) | 0.00% (`186.6`) | 0.00% (`193.4`) |
| 12 (`3.00%`) | Yes | 1.00% (`158.0`) | 0.00% (0.00%) | 0.00% (0.00%, `192.5`) | 0.00% (`196.2`) | 0.00% (`198.6`) |
| 16 (`4.00%`) | Yes | 3.90% (`175.9`) | 0.02% (0.00%) | 0.02% (0.00%, `198.0`) | 0.01% (`198.9`) | 0.00% (`199.7`) |
| 18 (`4.50%`) | Yes | **7.00%** (`177.3`) | 0.32% (0.30%) | 0.17% (0.20%, `198.9`) | 0.10% (`199.4`) | 0.03% (`199.9`) |
| 19 (`4.75%`) | Yes | **9.10%** (`176.9`) | 0.83% (0.90%) | 0.40% (0.30%, `199.1`) | 0.28% (`199.5`) | 0.07% (`199.9`) |
| 20 (`5.00%`) | Yes | **11.70%** (`175.5`) | **1.82%** (1.40%) | 0.86% (1.10%, `199.1`) | **0.67%** (`199.5`) | 0.19% (`199.9`) |
| 21 (`5.25%`) | No | **6.30%** (`173.1`) | 1.14% (0.80%) | **1.47%** (1.00%, `198.9`) | 0.49% (`199.4`) | **0.32%** (`199.8`) |
| 22 (`5.50%`) | No | 4.50% (`170.8`) | 0.70% (0.50%) | 0.95% (0.70%, `198.6`) | 0.32% (`199.2`) | 0.19% (`199.7`) |
| 24 (`6.00%`) | No | 2.40% (`162.6`) | 0.26% (0.00%) | 0.39% (0.20%, `197.2`) | 0.14% (`198.2`) | 0.07% (`199.1`) |
| 28 (`7.00%`) | No | 0.90% (`137.9`) | 0.03% (0.00%) | 0.07% (0.00%, `190.3`) | 0.03% (`192.9`) | 0.01% (`195.6`) |
| 32 (`8.00%`) | No | 0.40% (`110.3`) | 0.00% (0.00%) | 0.01% (0.00%, `177.4`) | 0.01% (`182.1`) | 0.00% (`187.1`) |
| 40 (`10.00%`) | No | 0.10% (`70.2`) | 0.00% (0.00%) | 0.00% (0.00%, `143.7`) | 0.00% (`151.3`) | 0.00% (`157.2`) |

Table 3 confirms two central properties (see also `../assets/naive_vs_sequential.png`, `../assets/decision_probabilities.png`, and `../assets/expected_sample_size.png`):

- **Uncorrected peeking fails catastrophically near the boundary:** Naive Peeking breaches the 5.0% ceiling across $K \in \{18, 19, 20, 21\}$, peaking at **11.7%** (`K = 20`), with minimum stopping sizes as low as `n = 2` or `n = 3` triggering false `FAIL` verdicts from tiny early clusters of regressions.
- **Empirical replay closely tracks exact DP (within Monte Carlo fluctuation):** Across all 14 values of $K$, the 1,000-seed empirical error rates and mean stopping sizes for the guarded procedures remain close to the exact DP theoretical values with expected Monte Carlo sampling variation (e.g., at `K = 20`, Single-Tier Sequential DP `0.86%` vs. empirical `1.10%`; at `K = 21`, DP `1.47%` vs. empirical `1.00%`), while exact DP error rates remain strictly below both the nominal 5.0% ceiling and the one-sided $\alpha_{\text{tier}} / 2$ theoretical upper bound (`2.5%` single-tier, `1.25%` Core, `0.625%` Outer).

### 6.3 Seed-42 Agent Trajectory Walkthrough

On `seed = 42` (`../assets/agent_trajectory.png`), `RulePolicy` executes 17 guarded tool calls (`0` guardrail rejections):
1. `run_health_check()` inspects the first `20` baseline-`A` items (`HEALTHY`, `acc_a = 0.700`, `parse = 1.000`, `20` uncached calls, `20` cached baseline-`A` entries).
2. `256px` samples checkpoints `n = 100` (`k = 3`, `CONTINUE`, `20` baseline-`A` cache hits), `n = 150` (`k = 4`, `CONTINUE`), and `n = 200` (`k = 4`, `p_pass = 0.00291 <= 0.003125` -> **`PASS`**).
3. `128px` reuses all `200` cached baseline-`A` calls (`200` free cache hits, only `200` new degraded-`B` calls) across `n = 100` (`k = 4`, `CONTINUE`), `n = 150` (`k = 7`, `CONTINUE`), and `n = 200` (`k = 7`, `p_pass = 0.08871` -> **`INCONCLUSIVE`**).
4. Remaining budget is `0/600` (`220` total cache hits, `alpha_spent = 0.03750 / 0.05000`); `inspect_regressions` inspects observed failures within `[:200]` on `256px` and `128px`, and `finalize_audit` marks unvisited `96px` as `INCONCLUSIVE (budget_exhausted_unvisited)` and reports `recommended_most_aggressive_safe_tier = "256px"`.

On the same `seed = 42`, `ScriptedAgentPolicy` probes `128px` first (`INCONCLUSIVE` at `n = 200`), falls back to `256px` (`PASS` at `n = 200`), uses the exact same `600/600` calls, `220` cache hits, and `0.03750` alpha, and outputs the exact same verdicts and safe-tier recommendation.

---

## 7. Threats to Validity & Limitations

1. **Synthetic vs. live VLM gap:** Synthetic frozen tables validate statistical calibration, guardrail enforcement, caching, and budget accounting, but do not yet measure real VLM error structure, calibration, or latency/cost trade-offs.
2. **Frozen-population replay scope:** Multi-seed offline replay quantifies permutation / sampling-order variability over a single frozen population; it does not capture live API stochasticity, backend version drift, or image-decoding noise across independent online runs.
3. **Conditional bias of early-stopped estimates:** Sample regression rates $k / n$ at early stopping are conditional on crossing a stopping boundary and are **not unbiased point estimators** of $K / N$. VisProbe explicitly attaches `STOPPING_BIAS_NOTE` to every report and bases terminal verdicts exclusively on the exact boundary tests.
4. **Conservatism under multi-tier splitting:** Union-bound allocation across 3 tiers and 3 checkpoints produces wide `INCONCLUSIVE` regions near the tolerance boundary (e.g., `128px` at 3% regression rate vs. 5% threshold). Applications needing higher power near the threshold should increase $N$ and final checkpoint size, or allocate more alpha to a priority tier.
5. **Task & transform scope:** Current evaluation is limited to binary Yes/No visual questions (POPE-style manifests) and deterministic bicubic resolution downsampling/upsampling (`v1-bicubic-rgb-png`). Open-ended generation, OCR, counting, and JPEG/token-pruning transforms require corresponding graders and transforms.
6. **Live parse failures & adversarial drift:** Even with `temperature = 0.0`, real VLMs can emit unparseable prose or exhibit non-determinism. VisProbe mitigates spurious `PASS` via `invalid_as_incorrect` scoring plus `min_valid_parse_rate = 0.90`, but severe API drift during a run violates the fixed-outcome assumption.

---

## 8. Reproducibility

All results, figures, and tests can be reproduced deterministically without API keys or external datasets:

```bash
# 1. Install VisProbe
pip install -e ".[dev]"

# 2. Run the full 128-test suite (either pytest or stdlib unittest)
pytest
# or:
python -m unittest discover -s tests

# 3. Verify bundled SYNTHETIC replay and guarded agent demos
visprobe demo --tier all --seed 42
visprobe replay --input examples/synthetic_demo.jsonl --tier 96px --seed 42
visprobe agent-demo --seed 42 --policy rule
visprobe agent-demo --seed 42 --policy scripted

# 4. Regenerate results/synthetic_baselines.json and all 4 PNGs in assets/
visprobe experiments \
  --num-seeds 500 \
  --boundary-seeds 1000 \
  --base-seed 0 \
  --budget 600 \
  --demo-seed 42 \
  --results-path results/synthetic_baselines.json \
  --assets-dir assets
```

To regenerate `examples/synthetic_demo.jsonl` programmatically:

```bash
python -c "from visprobe.demo_data import write_synthetic_demo_jsonl; write_synthetic_demo_jsonl('examples/synthetic_demo.jsonl')"
```
