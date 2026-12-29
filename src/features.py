"""Feature engineering: turns the four raw datasets into daily, tradable signals.

Rules every feature follows:
  1. Only information available at the close of the stamped day is used (see config lags).
  2. "Seasonal normal" values are computed from PRIOR years only, never from the future.
"""
import numpy as np
import pandas as pd

from .config import LAG_WEATHER_DAYS, LAG_INVENTORY_DAYS, LAG_POSITIONING_DAYS
from .data_loader import load_raw, roll_adjusted_returns

# Every feature below has one plain-English reason to exist (explained in the README) and
# shows up in the information-coefficient table, so its result can always be inspected.
FEATURE_GROUPS = {
    "price/curve": ["carry_z", "mom_60", "px_z_252"],
    "weather": ["wx_surprise_z"],
    "storage": ["surp_z", "surp_8w"],
    "positioning": ["mm_z52"],
    "composite": ["fund_score"],
}
# fund_score is just a clipped combination of two features already listed, so the linear
# model gets the ingredients rather than the sum
MODEL_FEATURES = [c for g, cols in FEATURE_GROUPS.items() if g != "composite" for c in cols]


def seasonal_norm(series, key, min_years=1):
    """Average of `series` for the same seasonal slot (e.g. ISO week) in PREVIOUS years.

    For each slot we take the yearly means, then use an expanding average that is
    shifted by one year, so the current year never sees itself. Returns NaN until at
    least `min_years` earlier years exist - this is why the usable sample starts in 2019.
    """
    df = pd.DataFrame({"v": series, "k": key, "y": series.index.year})
    out = pd.Series(index=series.index, dtype=float)
    for k, grp in df.groupby("k"):
        yearly = grp.groupby("y")["v"].mean()
        prior_mean = yearly.expanding().mean().shift(1)    # shift(1) = exclude the current year
        prior_count = yearly.expanding().count().shift(1)
        mapped = grp["y"].map(prior_mean)
        enough_history = grp["y"].map(prior_count) >= min_years
        out.loc[grp.index] = mapped.where(enough_history)
    return out


def zscore(series, window, min_periods=None):
    """Rolling z-score: how many standard deviations today is from the recent average."""
    min_periods = min_periods or max(10, window // 3)
    roll = series.rolling(window, min_periods=min_periods)
    return (series - roll.mean()) / roll.std()


def _price_features(F, px):
    """Price-based signals: curve steepness, 3-month trend and how stretched price is."""
    # >0 means contango (later contract dearer), <0 backwardation; z-scored over ~6 months
    carry = np.log(px["NG2"] / px["NG1"])
    F["carry_z"] = zscore(carry, 126)
    F["mom_60"] = F["ret"].rolling(60).sum()              # 3-month trend
    F["px_z_252"] = zscore(np.log(px["NG1"]), 252)        # price vs its own 1-year range
    return F


def _weather_features(F, wx):
    """Weather demand: HDD+CDD compared with what is normal for that calendar day."""
    w = wx.copy()
    day_of_year = np.minimum(w.index.dayofyear.values, 365)

    dev = {}
    for col in ["HDD", "CDD"]:
        smooth = w[col].rolling(21, min_periods=7).mean()   # 3-week average smooths daily noise
        dev[col] = smooth - seasonal_norm(smooth, day_of_year)
    # Cold in winter (HDD) and hot in summer (CDD) both mean more gas burned, so add them
    surprise = dev["HDD"] + dev["CDD"]
    w["wx_surprise_z"] = surprise / surprise.expanding(60).std()

    w = w.shift(freq=f"{LAG_WEATHER_DAYS}D")                 # apply availability lag
    F["wx_surprise_z"] = w["wx_surprise_z"].reindex(F.index, method="ffill")
    return F


def _storage_features(F, inv):
    """Storage surprise: was injection bigger or smaller than usual for this time of year?"""
    i = inv.copy()
    week = np.minimum(i.index.isocalendar().week.astype(int).values, 52)
    surprise = i["dInv"] - seasonal_norm(i["dInv"], week)    # positive = looser market = bearish
    i["surp_z"] = surprise / surprise.expanding(26).std()    # this week's surprise, standardised
    i["surp_8w"] = surprise.rolling(8).sum()                 # surplus/deficit built up over 2 months

    i = i.shift(freq=f"{LAG_INVENTORY_DAYS}D")
    for col in ["surp_z", "surp_8w"]:
        F[col] = i[col].reindex(F.index, method="ffill")
    return F


def _positioning_features(F, pos):
    """CFTC Commitments of Traders: how stretched are hedge funds (managed money)?"""
    mm_z52 = zscore(pos["Managed Money"], 52, 20)            # 1-year z-score of their net position
    mm_z52 = mm_z52.shift(freq=f"{LAG_POSITIONING_DAYS}D")   # Tuesday data is only public on Friday
    F["mm_z52"] = mm_z52.reindex(F.index, method="ffill")
    return F


def _composite_features(F):
    """The one cross-dataset feature: net fundamental tightness.

    Hotter/colder-than-normal weather raises demand; a bigger-than-normal storage injection
    loosens supply. So tightness = weather surprise - storage surprise (clipped to +-4).
    """
    F["fund_score"] = (F["wx_surprise_z"] - F["surp_z"]).clip(-4, 4)
    return F


def build_features(raw=None):
    """Assemble the full daily feature table. Returns (features_df, roll_dates).

    The `ret` column is the roll-adjusted daily log return that all strategies trade.
    `raw` lets callers pass in their own (prices, inventory, positioning, weather)
    frames - the look-ahead unit test uses this to feed in truncated history.
    """
    px, inv, pos, wx = raw if raw is not None else load_raw()
    ret, _, rolls = roll_adjusted_returns(px)

    prices = px.dropna()
    F = pd.DataFrame(index=ret.dropna().index)
    F["ret"] = ret.reindex(F.index)
    F["NG1"], F["NG2"] = prices["NG1"], prices["NG2"]

    F = _price_features(F, prices)
    F = _weather_features(F, wx)
    F = _storage_features(F, inv)
    F = _positioning_features(F, pos)
    F = _composite_features(F)
    return F, rolls
