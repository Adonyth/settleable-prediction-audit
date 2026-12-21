import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit import scoring


def approx(a, b, tol=1e-9):
    return abs(a - b) <= tol


def test_brier_hand_computed():
    # (0.9,1),(0.1,0),(0.5,1),(0.5,0): errors .01,.01,.25,.25 -> mean .13
    pairs = [(0.9, 1), (0.1, 0), (0.5, 1), (0.5, 0)]
    assert approx(scoring.brier(pairs), 0.13)


def test_constant_forecast_bss_zero():
    pairs = [(0.3, 1), (0.3, 0), (0.3, 0), (0.3, 1), (0.3, 0)]  # base rate 0.4 != 0.3
    # constant forecast equal to base rate -> BSS exactly 0
    pairs2 = [(0.4, 1), (0.4, 0), (0.4, 0), (0.4, 1), (0.4, 0)]
    assert approx(scoring.brier_skill_score(pairs2), 0.0)


def test_perfect_forecast():
    pairs = [(1.0, 1), (0.0, 0), (1.0, 1), (0.0, 0)]
    assert approx(scoring.brier(pairs), 0.0)
    assert approx(scoring.brier_skill_score(pairs), 1.0)
    assert approx(scoring.ece(pairs), 0.0)


def test_murphy_identity_with_distinct_forecasts():
    # With one forecast value per bin, decomposition reconstructs Brier exactly.
    pairs = [(0.1, 0), (0.1, 0), (0.1, 1), (0.9, 1), (0.9, 1), (0.9, 0), (0.5, 1), (0.5, 0)]
    dec = scoring.murphy_decomposition(pairs, n_bins=10)
    assert approx(dec["brier_from_decomposition"], dec["brier"], tol=1e-9)


def test_ece_hand_computed():
    # bin 0.0-0.1: two forecasts 0.05, outcomes 0,0 -> |0.05-0|=0.05, weight 2/4
    # bin 0.9-1.0: two forecasts 0.95, outcomes 1,1 -> |0.95-1|=0.05, weight 2/4
    pairs = [(0.05, 0), (0.05, 0), (0.95, 1), (0.95, 1)]
    assert approx(scoring.ece(pairs), 0.05)


def test_invalid_inputs_raise():
    for bad in [[(1.5, 1)], [(-0.1, 0)], [(0.5, 2)], [(float("nan"), 1)]]:
        try:
            scoring.brier(bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass


def test_bootstrap_ci_contains_point():
    pairs = [(0.8, 1), (0.7, 1), (0.2, 0), (0.4, 0), (0.6, 1), (0.3, 0)] * 5
    ci = scoring.bootstrap_ci(pairs, scoring.brier, n_resamples=500)
    assert ci["ci_lo"] <= ci["point"] <= ci["ci_hi"]


if __name__ == "__main__":
    test_brier_hand_computed()
    test_constant_forecast_bss_zero()
    test_perfect_forecast()
    test_murphy_identity_with_distinct_forecasts()
    test_ece_hand_computed()
    test_invalid_inputs_raise()
    test_bootstrap_ci_contains_point()
    print("ALL TESTS PASSED")
