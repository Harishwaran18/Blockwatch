## What changed

<!-- One paragraph. What and why. -->

## How it was verified

- [ ] `ruff check src tests examples scripts`
- [ ] `pytest -q`
- [ ] `python scripts/ci_smoke.py`

## Data provenance

- [ ] No generated-data number is mixed with a real-data number.
- [ ] New numbers are reproducible from a seeded script.
- [ ] No dataset or large artefact is committed.

## Checklist

- [ ] Tests added or updated for new behaviour.
- [ ] Docs updated if user-facing behaviour changed.
- [ ] `CHANGELOG.md` updated under `[Unreleased]`.
