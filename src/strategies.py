"""The two strategy families: a transparent rule-based composite and walk-forward ML models."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import OOS_START


LEG_NAMES = ("weather", "storage", "positioning", "curve")


def signal_legs(F):
    """The four building blocks of the rule-based strategy, each oriented so + = bullish.

      weather surprise  (+)  hotter/colder than normal -> more gas burn -> bullish
      storage surprise  (-)  bigger-than-normal injection -> looser market -> bearish
      managed-money z   (-)  heavy speculative length is a crowded trade -> contrarian bearish
      carry z           (-)  steep contango hints at oversupply -> bearish front month

    The signs come from market logic, chosen before looking at any returns.
    """
    legs = pd.concat([F["wx_surprise_z"], -F["surp_z"], -F["mm_z52"], -F["carry_z"]], axis=1)
    legs.columns = LEG_NAMES
    return legs.clip(-3, 3)                       # stop one extreme reading from dominating


def rule_based_signal(F, use=LEG_NAMES, span=5):
    """Strategy A: average the chosen legs. Nothing is fitted, so there is nothing to overfit.

    `use` picks which legs to include (handy for ablation) and `span` is the EMA length
    that stops the position flipping around every day.
    """
    legs = signal_legs(F)[list(use)]
    score = legs.mean(axis=1, skipna=False) / 1.5  # skipna=False -> stay flat until all data exists
    return score.clip(-1, 1).ewm(span=span).mean()


def single_leg_signal(F, leg, span=5):
    """Trade one leg on its own, to see which part of the composite actually carries weight."""
    return (signal_legs(F)[leg] / 1.5).clip(-1, 1).ewm(span=span).mean()


def blend_signals(signals):
    """Equal-risk blend of several signals (strategy C).

    Each signal is divided by its own expanding standard deviation (so nobody dominates
    just because it has bigger raw numbers), averaged, then squashed with tanh.
    Only past data enters the standard deviation, so there is no look-ahead.
    """
    scaled = [s / s.expanding(60).std() for s in signals]
    return np.tanh(pd.concat(scaled, axis=1).mean(axis=1))


def walk_forward_predictions(F, features, horizon, start=OOS_START, refit="QS"):
    """Out-of-sample predictions of the next-`horizon`-day return, refit every quarter.

    At each refit date the model only sees data that was fully known back then:
      * expanding training window (everything before the refit date),
      * a purge gap of ~9 calendar days so overlapping 5-day targets can't leak,
      * scaling statistics computed on the training set only.
    Predictions are divided by their in-sample std, so tanh() of them is a sensible
    position size. The model is a heavily shrunk Ridge regression: simple, and its
    weights can be inspected, which matters when the data is this small.
    """
    data = F[features + ["fwd5", "ret"]].dropna()
    preds = pd.Series(index=data.index, dtype=float)

    refit_dates = list(pd.date_range(start, data.index.max(), freq=refit))
    refit_dates.append(data.index.max() + pd.Timedelta(days=1))   # sentinel for the last window

    for begin, end in zip(refit_dates[:-1], refit_dates[1:]):
        train = data[data.index < begin - pd.Timedelta(days=9)]   # purge overlap with the test window
        test = data[(data.index >= begin) & (data.index < end)]
        if len(train) < 250 or len(test) == 0:
            continue                                              # not enough history yet

        # standardise with TRAIN statistics only, and clip outliers to tame fat tails
        mu, sd = train[features].mean(), train[features].std().replace(0, 1)
        X_train = ((train[features] - mu) / sd).clip(-4, 4)
        X_test = ((test[features] - mu) / sd).clip(-4, 4)
        # winsorise the target too; a few huge NG days would otherwise drive the fit
        lo, hi = train["fwd5"].quantile(.02), train["fwd5"].quantile(.98)
        y_train = train["fwd5"].clip(lo, hi)

        # very strong penalty: ~1,000 noisy observations can't support big coefficients
        m = Ridge(alpha=len(train) * 2.0)
        m.fit(X_train, y_train)

        scale = np.std(m.predict(X_train)) + 1e-9
        preds.loc[test.index] = m.predict(X_test) / scale

    return preds.reindex(F.index)


def prediction_to_signal(pred):
    """Squash a standardised prediction into (-1, 1) and smooth it a little."""
    return np.tanh(pred).ewm(span=5).mean()
