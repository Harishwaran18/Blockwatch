# Contributing

Thanks for helping. BlockWatch is research code with a small surface area; the
rules are short.

## Development setup

```bash
git clone https://github.com/Harishwaran18/Blockwatch
cd Blockwatch
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Before opening a PR

```bash
ruff check src tests examples scripts
ruff format --check src tests examples scripts
pytest -q
python scripts/ci_smoke.py
```

All four must pass. CI runs the same commands on Python 3.9-3.12.

## What we look for

* **Reproducibility.** Any new number in the docs must be produced by a script
  in `scripts/` and seeded.
* **Honesty about data.** Generated and real (DeepSense) results stay in
  separate sections. Never pool them. Never call a synthetic fixture real data.
* **Physics.** Changes to `physics.py` need a test that pins the limiting cases
  (empty aperture, half-plane, fully blocked).
* **Small models.** The CPU budget is deliberate. A new architecture must run
  in the CI smoke test in under a minute for one epoch.
* **No new hard dependencies** without a discussion in an issue. Optional
  integrations go behind an import guard and an `is_available()` function.

## Commit messages

Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`,
`perf:`, `chore:`). Keep the subject under 72 characters.

## Reporting results

If you run the generator or a model on new data, open an issue with the
**external run** template. Adoption by third parties is an explicit success
criterion for this project.

## Code of conduct

By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).
