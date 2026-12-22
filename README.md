# Settleable-Prediction Calibration Audit

**Scores are only worth trusting after reality has settled them.**

This repository audits the calibration of frontier-model probability forecasts
on events that will actually resolve. Models assign probabilities to a frozen
pool of settleable questions; predictions, prompts, and scoring code are
committed before any event resolves; outcomes are then settled against named
public sources and scored with proper scoring rules.

## Method

- **Event pool** (`events/`): binary questions with explicit resolution
  criteria and a named resolution source, all resolving after the freeze.
  Batch 1 (`pool_v1.jsonl`, 32 events) covers NFL results, BLS data
  releases, market closes, and weather thresholds resolving
  2026-12-31 – 2027-01-20.
- **Freeze discipline** (`audit/freeze.py`): predictions are hash-committed
  in a manifest before resolution; the freeze refuses any prediction
  timestamped at or after its event's resolution (contamination guard).
  Git history is the timestamp evidence. Settlement appends outcomes;
  predictions are never edited.
- **Scoring** (`audit/scoring.py`): Brier score, Brier Skill Score against
  the empirical base rate, Murphy decomposition (reliability − resolution +
  uncertainty), ECE under equal-width and equal-mass binning with per-bin
  counts, and bootstrap confidence intervals. Every score reports its `n`;
  small categories get descriptive statistics only.
- **Failure taxonomy**: large-error predictions are classified
  (overconfidence, base-rate neglect, stale information, category-specific
  bias) with concrete cases.

This is a calibration audit, not a model capability ranking. Conclusions
claim only what the settled data supports.

## Status

- [x] Scoring engine + hand-computed tests (`tests/`)
- [x] Event pool v1 (32 events, resolution criteria verified 2026-12-21)
- [x] Elicitation runner (`audit/elicit.py`; see `predictions/RUNBOOK.md`)
- [x] Prediction freeze (2026-12-22): 4 models, 32 events each, 128
  predictions; roster and its limits in `predictions/ROSTER_batch1.md`
- [ ] Settlement of batch 1 (first event resolves 2027-01-01, last
  2027-01-20)
- [ ] Writeup (by 2027-01-25)

## Related work

- Public evidence layer for the ECMWF AI Weather Quest (same settlement
  discipline applied to weather forecasts):
  https://huggingface.co/datasets/Adonyth/omytea-public-evidence
- Maintainer: Jiaxuan Chen ([@Adonyth](https://github.com/Adonyth))

## License

Code: MIT. Event questions and settlement records: CC BY 4.0.
