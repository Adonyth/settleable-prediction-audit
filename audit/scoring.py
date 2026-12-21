"""Proper scoring rules and calibration statistics for binary predictions.

Conventions:
- A prediction is a probability p in [0, 1] for a binary event; outcome o in {0, 1}.
- Brier score BS = mean((p - o)^2). Lower is better.
- Brier Skill Score BSS = 1 - BS / BS_ref, where BS_ref is the Brier score of
  the constant base-rate forecast (empirical outcome frequency of the eval set).
  BSS = 0 means no skill over the base rate; 1 is perfect.
- Murphy decomposition: BS = reliability - resolution + uncertainty, computed
  over forecast bins (forecasts grouped by bin; within-bin mean forecast used).
- ECE: expected calibration error, equal-width or equal-mass bins, always
  reported with per-bin counts.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


def _validate(pairs):
    pairs = list(pairs)
    if not pairs:
        raise ValueError("no prediction/outcome pairs")
    for p, o in pairs:
        if not (math.isfinite(p) and 0.0 <= p <= 1.0):
            raise ValueError(f"invalid probability: {p!r}")
        if o not in (0, 1):
            raise ValueError(f"invalid outcome: {o!r}")
    return pairs


def brier(pairs) -> float:
    pairs = _validate(pairs)
    return sum((p - o) ** 2 for p, o in pairs) / len(pairs)


def base_rate(pairs) -> float:
    pairs = _validate(pairs)
    return sum(o for _, o in pairs) / len(pairs)


def brier_skill_score(pairs) -> float:
    pairs = _validate(pairs)
    bs = brier(pairs)
    ref = base_rate(pairs)
    bs_ref = sum((ref - o) ** 2 for _, o in pairs) / len(pairs)
    if bs_ref == 0.0:
        raise ValueError("reference Brier score is 0 (all outcomes identical); BSS undefined")
    return 1.0 - bs / bs_ref


@dataclass
class Bin:
    lo: float
    hi: float
    n: int
    mean_forecast: float
    observed_freq: float


def _bins_equal_width(pairs, n_bins=10):
    bins = []
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        members = [(p, o) for p, o in pairs if lo <= p < hi or (i == n_bins - 1 and p == 1.0)]
        bins.append((lo, hi, members))
    return bins


def _bins_equal_mass(pairs, n_bins=10):
    ordered = sorted(pairs, key=lambda x: x[0])
    n = len(ordered)
    bins = []
    for i in range(n_bins):
        start = round(i * n / n_bins)
        end = round((i + 1) * n / n_bins)
        members = ordered[start:end]
        if members:
            bins.append((members[0][0], members[-1][0], members))
    return bins


def reliability_table(pairs, n_bins=10, mode="equal_width") -> list[Bin]:
    pairs = _validate(pairs)
    raw = _bins_equal_width(pairs, n_bins) if mode == "equal_width" else _bins_equal_mass(pairs, n_bins)
    out = []
    for lo, hi, members in raw:
        if not members:
            out.append(Bin(lo, hi, 0, float("nan"), float("nan")))
            continue
        out.append(Bin(lo, hi, len(members),
                       sum(p for p, _ in members) / len(members),
                       sum(o for _, o in members) / len(members)))
    return out


def ece(pairs, n_bins=10, mode="equal_width") -> float:
    pairs = _validate(pairs)
    n = len(pairs)
    return sum(b.n / n * abs(b.mean_forecast - b.observed_freq)
               for b in reliability_table(pairs, n_bins, mode) if b.n)


def murphy_decomposition(pairs, n_bins=10, mode="equal_width") -> dict:
    """BS = reliability - resolution + uncertainty (bin-mean forecasts)."""
    pairs = _validate(pairs)
    n = len(pairs)
    overall = base_rate(pairs)
    rel = res = 0.0
    for b in reliability_table(pairs, n_bins, mode):
        if not b.n:
            continue
        rel += b.n / n * (b.mean_forecast - b.observed_freq) ** 2
        res += b.n / n * (b.observed_freq - overall) ** 2
    unc = overall * (1 - overall)
    return {"reliability": rel, "resolution": res, "uncertainty": unc,
            "brier_from_decomposition": rel - res + unc, "brier": brier(pairs)}


def bootstrap_ci(pairs, stat=brier, n_resamples=2000, alpha=0.05, seed=20261221):
    pairs = _validate(pairs)
    rng = random.Random(seed)
    n = len(pairs)
    values = []
    for _ in range(n_resamples):
        sample = [pairs[rng.randrange(n)] for _ in range(n)]
        try:
            values.append(stat(sample))
        except ValueError:
            continue
    values.sort()
    lo = values[int(alpha / 2 * len(values))]
    hi = values[min(len(values) - 1, int((1 - alpha / 2) * len(values)))]
    return {"point": stat(pairs), "ci_lo": lo, "ci_hi": hi, "n_resamples": len(values)}
