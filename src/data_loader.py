"""Loading the raw CSVs and turning the NG1 price series into proper, roll-adjusted returns."""
import numpy as np
import pandas as pd

from .config import DATA_DIR


def _parse_dates(s):
    """The CSVs use day-first dates (e.g. 28-05-2024), so pandas needs to be told."""
    return pd.to_datetime(s, dayfirst=True)


def load_raw():
    """Read the five CSV files and return (prices, inventory, positioning, weather).

    Every frame comes back indexed by date and sorted oldest -> newest, because the
    files are stored newest-first and rolling/shift logic needs chronological order.
    """
    px = pd.read_csv(DATA_DIR + "Natural_Gas_Data_prices.csv")
    px["Date"] = _parse_dates(px["Date"])
    px = px.set_index("Date").sort_index()

    # The inventory file has a long tail of empty rows at the bottom, so drop them.
    # Note: despite its name this holds the WEEKLY CHANGE in storage (injection +,
    # withdrawal -), not the total stock. Mean is ~0 and winters are negative.
    inv = pd.read_csv(DATA_DIR + "inventory.csv").dropna()
    inv.columns = ["Date", "dInv"]
    inv["Date"] = _parse_dates(inv["Date"])
    inv = inv.set_index("Date").sort_index()

    pos = pd.read_csv(DATA_DIR + "Natural_Gas_Data_positioning.csv")
    pos["Date"] = _parse_dates(pos["Date"])
    pos = pos.set_index("Date").sort_index()

    # Heating and cooling degree days live in two separate files; merge into one frame.
    hdd = pd.read_csv(DATA_DIR + "HDD.csv")
    cdd = pd.read_csv(DATA_DIR + "CDD.csv")
    hdd["Date"], cdd["Date"] = _parse_dates(hdd["Date"]), _parse_dates(cdd["Date"])
    wx = hdd.merge(cdd, on="Date").set_index("Date").sort_index()

    return px, inv, pos, wx


def detect_rolls(px):
    """Find the day each month on which the 'front month' series switches contracts.

    NG1 is a spliced series: the day after a contract expires it suddenly shows the
    price of what used to be NG2. If we ignore that we get fake returns (the "roll gap").

    Method: expiry is always near month-end, so for each month look at the last ~8 days
    (plus the first day of the next month) and pick the day where today's NG1 sits much
    closer to yesterday's NG2 than to yesterday's NG1. That is the roll.
    """
    p = px.dropna().copy()
    p["ng2_prev"] = p["NG2"].shift(1)
    p["ng1_prev"] = p["NG1"].shift(1)
    # negative score = "NG1 today looks like yesterday's NG2" = likely a roll day
    p["score"] = (p["NG1"] - p["ng2_prev"]).abs() - (p["NG1"] - p["ng1_prev"]).abs()

    rolls = []
    for month in p.index.to_period("M").unique():
        month_end = month.end_time.normalize()
        window = p[(p.index >= month_end - pd.Timedelta(days=8)) &
                   (p.index <= month_end + pd.Timedelta(days=1))]
        if len(window) == 0:
            continue
        candidate = window["score"].idxmin()
        # only accept it if the evidence is clear (1 cent margin), otherwise skip the month
        if window.loc[candidate, "score"] < -0.01:
            rolls.append(candidate)
    return pd.DatetimeIndex(rolls)


def roll_adjusted_returns(px):
    """Daily log returns for the front-month contract with roll gaps removed.

    On a roll day the contract that is NG1 today was NG2 yesterday, so the honest
    return is NG1_today / NG2_yesterday - 1 instead of NG1_today / NG1_yesterday - 1.

    Returns (adjusted_log_returns, naive_log_returns, roll_dates).
    """
    p = px.dropna().copy()
    rolls = detect_rolls(px)

    naive = p["NG1"].pct_change()
    adjusted = naive.copy()
    prev_ng2 = p["NG2"].shift(1)
    adjusted.loc[rolls] = (p["NG1"] / prev_ng2 - 1).loc[rolls]

    # log returns add up over time, which makes cumulative P&L and rolling sums easy
    return np.log1p(adjusted), np.log1p(naive), rolls
