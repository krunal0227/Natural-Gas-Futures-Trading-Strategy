"""Sanity tests that guard against the classic backtest bug: using the future.

Run with:  pytest -q   (from the project root, with the CSVs in data/)
"""
import numpy as np
import pandas as pd

from src.backtest import run_backtest
from src.data_loader import load_raw
from src.features import build_features, seasonal_norm


def test_features_do_not_change_when_future_data_is_removed():
    """If a feature on day t secretly used later data, cutting the history would change it."""
    raw = load_raw()
    cutoff = pd.Timestamp("2022-06-30")
    truncated = tuple(df[df.index <= cutoff] for df in raw)

    full, _ = build_features(raw)
    cut, _ = build_features(truncated)

    # compare only well before the cut: the very last month legitimately has an
    # incomplete roll-detection window
    check_until = cutoff - pd.Timedelta(days=45)
    a = full[full.index <= check_until]
    b = cut[cut.index <= check_until]
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)


def test_seasonal_norm_never_uses_the_current_year():
    """Each year's value equals its year number, so the norm for year Y must be the mean of earlier years."""
    idx = pd.date_range("2018-01-01", "2022-12-31", freq="W")
    s = pd.Series(idx.year.astype(float), index=idx)
    norm = seasonal_norm(s, idx.isocalendar().week.astype(int).clip(upper=52).values)
    assert norm[idx.year == 2018].isna().all()            # no history yet
    assert np.isclose(norm[idx.year == 2020].dropna().iloc[0], np.mean([2018, 2019]))
    assert np.isclose(norm[idx.year == 2022].dropna().iloc[0], np.mean([2018, 2019, 2020, 2021]))


def test_execution_lag_removes_same_day_information():
    """A signal that just copies today's return must NOT make money: we only trade it tomorrow."""
    rng = np.random.default_rng(0)
    ret = pd.Series(rng.normal(0, 0.03, 5000), index=pd.bdate_range("2000-01-03", periods=5000))
    cheat = np.sign(ret)                                   # knows today's return at today's close
    net, _ = run_backtest(ret, cheat, vol_target=False, tc_bps=0)
    sharpe = net.mean() / net.std() * np.sqrt(252)
    assert abs(sharpe) < 1.0                               # ~N(0, 0.22) for pure noise


def test_roll_adjustment_removes_artificial_jumps():
    """Adjusted returns should have no more extreme days than the naive series."""
    from src.data_loader import roll_adjusted_returns
    px = load_raw()[0]
    adj, naive, rolls = roll_adjusted_returns(px)
    assert len(rolls) > 60
    assert (adj.abs() > 0.10).sum() < (naive.abs() > 0.10).sum()
