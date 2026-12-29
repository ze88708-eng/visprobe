# Contributing to VisProbe

Thank you for your interest in contributing to VisProbe.

## Development Setup

VisProbe requires Python 3.11 or 3.12.

```bash
pip install -e ".[dev]"
```

Run the test suite before opening a pull request:

```bash
pytest
```

If you are working in an environment without `pytest`, the entire test suite also runs with the Python standard library:

```bash
python -m unittest discover -s tests
```

## Core Guidelines

1. **Preserve statistical and budget guardrails.** Do not bypass `AuditConfig`, `TierAlphaLedger`, `BudgetGuard`, or `AuditSession` invariants. Any new agent policy or tool must keep `PASS / FAIL / INCONCLUSIVE` verdicts owned strictly by the deterministic statistical engine.
2. **Never commit credentials or live caches.** API keys must only be loaded via environment variables (`VISPROBE_API_KEY`, `VISPROBE_AGENT_API_KEY`). Never commit `.env` files, API tokens, or local SQLite cache databases.
3. **Keep data provenance explicit.** Synthetic outputs and demo fixtures must always be labeled `SYNTHETIC` and never presented as real VLM benchmark results. Do not commit raw POPE annotations or MSCOCO images.
4. **Update tests and docs together.** Add unit tests under `tests/` for new behavior or bug fixes. If experiment parameters or outputs change, regenerate `results/synthetic_baselines.json` and `assets/*.png` via `visprobe experiments` and keep numbers in `README.md` and `docs/technical_report.md` synchronized.

## Pull Request Checklist

- [ ] All tests pass (`pytest` / `python -m unittest discover -s tests`).
- [ ] No real API keys, `.env` files, cache `.sqlite` files, or large dataset files are included.
- [ ] Documentation and synthetic disclaimers remain accurate and consistent with `results/synthetic_baselines.json`.
