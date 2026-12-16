"""Tests for analysis/w_pilot.py (window means, s_Y, validation)."""
import os

import numpy as np
import pandas as pd
import pytest

from analysis.w_pilot import (DAYS_PER_MONTH, RUN_COLUMNS, ValidationError, daily_to_monthly,
                              load_runs, parse_run_name, spread, tidy_table, w_grid, window_means)

H = 1000


def make_daily(monthly_emp, monthly_unsat):
    """Build a daily run.csv frame whose row 21k holds month k's values (k = 1..len).

    Adds one extra month at the end, as in a real run (month `months` is never read).
    Returns (daily, months).
    """
    months = len(monthly_emp) + 1
    n = DAYS_PER_MONTH * months
    daily = pd.DataFrame(0.0, index=pd.RangeIndex(n), columns=RUN_COLUMNS)
    emp = np.zeros(n)
    unsat = np.zeros(n)
    for k, (e, u) in enumerate(zip(monthly_emp, monthly_unsat), start=1):
        # Employment for month k is constant over days 21(k-1)+1 .. 21k
        emp[DAYS_PER_MONTH * (k - 1) + 1: DAYS_PER_MONTH * k + 1] = e
        # UnsatisfiedDemandPct for month k appears on day 21k and stays for 21 days
        unsat[DAYS_PER_MONTH * k: DAYS_PER_MONTH * (k + 1)] = u
    daily["Employment"] = emp.astype(int)
    daily["UnsatisfiedDemandPct"] = unsat
    return daily, months


def write_run(root, name, daily, months):
    folder = os.path.join(root, name)
    os.makedirs(folder)
    daily.to_csv(os.path.join(folder, "run.csv"))
    pd.DataFrame({"month": range(1, months + 1), "month_wall_s": 1.0}).to_csv(
        os.path.join(folder, "timings.csv"), index=False)


# ---------------------------------------------------------------- window means

def test_cumsum_window_means_match_naive_loop():
    rng = np.random.default_rng(0)
    y = rng.normal(size=999)
    for B in (0, 250, 500):
        Ws = w_grid(len(y), B, 50)
        fast = window_means(y, B, Ws)
        # naive: months t = B+1..B+W are y[B .. B+W-1]
        naive = np.array([sum(y[t - 1] for t in range(B + 1, B + W + 1)) / W for W in Ws])
        np.testing.assert_allclose(fast, naive, rtol=1e-12, atol=1e-12)


def test_w_grid_stops_at_T_minus_B():
    assert list(w_grid(999, 250, 50)) == list(range(50, 701, 50))
    assert list(w_grid(999, 500, 50)) == list(range(50, 451, 50))
    assert list(w_grid(1000, 500, 50))[-1] == 500


def test_constant_series_gives_zero_spread():
    T = 999
    per_seed = np.vstack([window_means(np.full(T, 7.0), 250, w_grid(T, 250, 50))
                          for _ in range(5)])
    s_Y, mean = spread(per_seed)
    np.testing.assert_array_equal(s_Y, 0.0)
    np.testing.assert_allclose(mean, 7.0)


# ---------------------------------------------------------------- hand-computed case

# seed 1: Y = 1, 2, 3, 4   seed 2: Y = 1, 4, 7, 10   (months 1..4), B = 1
#   W=1: means 2, 4    -> mean 3, s = sqrt((1 + 1) / 1)       = sqrt(2)
#   W=2: means 2.5,5.5 -> mean 4, s = sqrt((2.25 + 2.25) / 1) = 1.5 sqrt(2)
#   W=3: means 3, 7    -> mean 5, s = sqrt((4 + 4) / 1)       = 2 sqrt(2)
SEED1 = [1, 2, 3, 4]
SEED2 = [1, 4, 7, 10]
EXP_MEANS1 = [2.0, 2.5, 3.0]
EXP_MEANS2 = [4.0, 5.5, 7.0]
EXP_MEAN = [3.0, 4.0, 5.0]
EXP_S = [np.sqrt(2), 1.5 * np.sqrt(2), 2 * np.sqrt(2)]


def test_hand_computed_two_seeds_four_months():
    Ws = [1, 2, 3]
    m1 = window_means(SEED1, 1, Ws)
    m2 = window_means(SEED2, 1, Ws)
    np.testing.assert_allclose(m1, EXP_MEANS1)
    np.testing.assert_allclose(m2, EXP_MEANS2)
    s_Y, mean = spread(np.vstack([m1, m2]))
    np.testing.assert_allclose(mean, EXP_MEAN)
    np.testing.assert_allclose(s_Y, EXP_S)


def test_hand_computed_case_through_daily_files():
    """Same case, but going through daily->monthly conversion and the tidy table.

    Unemployment = H - Employment, so put Employment = H - Y; UnsatisfiedDemandPct = Y.
    """
    runs = []
    for a, y in ((1, SEED1), (2, SEED2)):
        daily, months = make_daily([H - v for v in y], y)
        monthly = daily_to_monthly(daily, months, H)
        np.testing.assert_array_equal(monthly["Unemployment"], y)
        np.testing.assert_array_equal(monthly["UnsatisfiedDemandPct"], y)
        runs.append({"model": "m", "abm_seed": a, "samp_seed": 1, "monthly": monthly})
    tidy = tidy_table(runs, burnins=[1], w_step=1)
    for output in ("Unemployment", "UnsatisfiedDemandPct"):
        d = tidy[tidy.output == output].sort_values("W")
        assert list(d.W) == [1, 2, 3]
        assert (d.n_seeds == 2).all()
        np.testing.assert_allclose(d.mean_of_window_means, EXP_MEAN)
        np.testing.assert_allclose(d.s_Y, EXP_S)


# ---------------------------------------------------------------- validation

def test_validation_fails_on_missing_month(tmp_path):
    daily, months = make_daily([900] * 4, [1.0] * 4)
    # drop all 21 days of month 2
    daily = daily.drop(index=range(DAYS_PER_MONTH + 1, 2 * DAYS_PER_MONTH + 1))
    with pytest.raises(ValidationError, match="missing"):
        daily_to_monthly(daily, months, H)
    # same through the loader
    write_run(tmp_path, "m_seed1_m5_x_s1_gh200", daily, months)
    with pytest.raises(ValidationError, match="missing"):
        load_runs(str(tmp_path), "*", H)


def test_validation_fails_on_truncated_run():
    daily, months = make_daily([900] * 4, [1.0] * 4)
    with pytest.raises(ValidationError, match="expected"):
        daily_to_monthly(daily.iloc[:-DAYS_PER_MONTH], months, H)


def test_validation_fails_on_bad_name(tmp_path):
    with pytest.raises(ValidationError, match="does not match"):
        parse_run_name("gemma_a1_s1")
    daily, months = make_daily([900] * 4, [1.0] * 4)
    write_run(tmp_path, "gemma_a1_s1", daily, months)
    with pytest.raises(ValidationError, match="does not match"):
        load_runs(str(tmp_path), "*", H)


def test_parse_real_name():
    assert parse_run_name("qwen38_27b-fp8_seed4_m1000_noband_both_info_s1_gh200") == {
        "model": "qwen38_27b-fp8", "abm_seed": 4, "samp_seed": 1, "months": 1000}
