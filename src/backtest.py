"""Backtesting utilities: position sizing, P&L with costs, performance stats, significance test."""
import numpy as np
import pandas as pd

from .config import TARGET_VOL, MAX_LEVERAGE, TC_BPS


def vol_scale(ret, signal, target_vol=TARGET_VOL):
    """Turn a raw signal (roughly -1..+1) into a position that targets constant volatility.

    Natural gas vol swings between ~40% and 100%+, so without this a calm month and a
    crazy month would have wildly different risk. We scale by recent EWMA volatility
    (shifted one day so today's return can't leak into today's sizing) and cap leverage.
    """
    vol = ret.ewm(span=40, min_periods=20).std().shift(1) * np.sqrt(252)
    return (signal * (target_vol / vol)).clip(-MAX_LEVERAGE, MAX_LEVERAGE)


def run_backtest(ret, signal, start=None, tc_bps=TC_BPS, vol_target=True):
    """Simulate a daily strategy and return (net_daily_pnl, positions).

    The signal is computed at the close of day t, but we only get filled for day t+1's
    return - that single `.shift(1)` is what prevents look-ahead bias.
    Costs are charged on every change in position size.
    """
    pos = vol_scale(ret, signal) if vol_target else signal
    pos = pos.shift(1)                       # trade tomorrow on today's information

    gross = pos * ret
    cost = pos.diff().abs() * tc_bps / 1e4
    net = (gross - cost.fillna(0)).dropna()

    if start:                                # evaluation window (e.g. out-of-sample only)
        net = net[net.index >= start]
        pos = pos[pos.index >= start]
    return net, pos


def performance_stats(net, pos):
    """Headline numbers for one P&L series: return, vol, Sharpe, drawdown, turnover."""
    ann_ret = net.mean() * 252
    ann_vol = net.std() * np.sqrt(252)
    equity = net.cumsum()                    # log returns, so cumulative sum is the equity curve
    max_dd = (equity - equity.cummax()).min()
    return {
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
        "max_dd": max_dd,
        "calmar": ann_ret / abs(max_dd) if max_dd < 0 else np.nan,
        "hit": (net[net != 0] > 0).mean(),   # share of winning days (ignoring flat days)
        "turnover_pa": pos.diff().abs().mean() * 252,
        "n_days": len(net),
    }


def bootstrap_sharpe_pvalue(net, n_draws=2000, block=10):
    """How often would pure noise produce a Sharpe at least this high?

    We demean the returns (so the true Sharpe is zero), resample them in 10-day blocks
    to keep volatility clustering, and count how many resampled Sharpes beat the real one.
    A small p-value (<0.05) would suggest real skill; a big one says "could be luck".
    """
    x = (net - net.mean()).values
    observed = net.mean() / net.std() * np.sqrt(252)
    T = len(x)
    beats = 0
    for _ in range(n_draws):
        starts = np.random.randint(0, T, T // block + 1)
        idx = np.concatenate([np.arange(s, s + block) % T for s in starts])[:T]
        sample = x[idx]
        beats += (sample.mean() / sample.std() * np.sqrt(252)) >= observed
    return beats / n_draws


def summarise(results):
    """Stack stats for several strategies into one table. results = {name: (net, pos)}."""
    rows = {}
    for name, (net, pos) in results.items():
        row = performance_stats(net, pos)
        row["p_boot"] = bootstrap_sharpe_pvalue(net)
        rows[name] = row
    return pd.DataFrame(rows).T


def rolling_sharpe(net, window=126):
    """Rolling ~6-month Sharpe, to see whether performance is steady or comes in bursts."""
    return net.rolling(window).mean() / net.rolling(window).std() * np.sqrt(252)
