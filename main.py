"""Run the full research pipeline: data checks -> feature IC -> strategies -> results.

Usage:  python main.py > results/output.txt
Figures are saved to results/figures/.
"""
import warnings

import matplotlib
matplotlib.use("Agg")                  # no display needed, we only save PNGs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config
from src.backtest import (bootstrap_sharpe_pvalue, performance_stats, rolling_sharpe, run_backtest,
                          summarise)
from src.features import FEATURE_GROUPS, MODEL_FEATURES, build_features
from src.strategies import (LEG_NAMES, blend_signals, prediction_to_signal, rule_based_signal,
                            single_leg_signal, walk_forward_predictions)

warnings.filterwarnings("ignore")
np.random.seed(config.RANDOM_SEED)
pd.set_option("display.width", 200)

H = config.HORIZON
OOS = config.OOS_START
FIG_DIR = config.RESULTS_DIR + "figures/"


def section(title):
    """Print a banner so the long console output is easy to scan."""
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def feature_ic_table(F):
    """Information coefficient (rank correlation) of every feature with the forward return.

    Overlapping 5-day windows inflate significance, so the t-stat is computed on a
    non-overlapping subsample (every 5th day). The last column shows how often the IC
    keeps the same sign across calendar years - a quick stability check.
    """
    D = F.dropna()
    sparse = D.iloc[::H]
    rows = []
    for group, cols in FEATURE_GROUPS.items():
        for c in cols:
            ic5 = spearmanr(D[c], D["fwd5"])[0]
            ic1 = spearmanr(D[c], D["fwd1"])[0]
            ic_sparse = spearmanr(sparse[c], sparse["fwd5"])[0]
            t = ic_sparse * np.sqrt((len(sparse) - 2) / (1 - ic_sparse ** 2))
            by_year = D.groupby(D.index.year).apply(lambda x: spearmanr(x[c], x["fwd5"])[0])
            consistency = (np.sign(by_year) == np.sign(ic5)).mean()
            rows.append([group, c, ic1, ic5, ic_sparse, t, consistency])
    cols = ["group", "feature", "IC_1d", "IC_5d", "IC_5d_nonoverlap", "t_stat", "yr_sign_consistency"]
    return pd.DataFrame(rows, columns=cols)


def sharpe_by_group(strats, month_filter):
    """Annualised Sharpe of each strategy restricted to the given months."""
    out = {}
    for name, (net, _) in strats.items():
        sub = net[np.isin(net.index.month, month_filter)]
        out[name] = sub.mean() / sub.std() * np.sqrt(252)
    return pd.Series(out)


def main():
    F, rolls = build_features()
    F["fwd1"] = F["ret"].shift(-1)
    F["fwd5"] = F["ret"].rolling(H).sum().shift(-H)   # sum of the NEXT 5 daily returns (the target)
    ret = F["ret"]

    # ------------------------------------------------------------------ data checks
    section("0. DATA CHECKS")
    print(f"Trading days with valid prices: {len(F)}  ({F.index.min().date()} -> {F.index.max().date()})")
    print(f"Detected {len(rolls)} contract rolls. Naive NG1 daily-return std "
          f"{np.log(F.NG1).diff().std():.4f}; roll-adjusted std {ret.std():.4f}")
    print("inventory.csv holds WEEKLY NET CHANGES (injection +/withdrawal -), not stock levels.")
    print(f"First date with every feature available: {F.dropna().index.min().date()} "
          f"({len(F.dropna())} rows).")

    # ------------------------------------------------------------------ feature analysis
    section("1. FEATURE ANALYSIS: information coefficients vs next-5d return")
    ic = feature_ic_table(F)
    print(ic.round(3).to_string(index=False))
    print("\n|t|>2 on non-overlapping data is the (weak) bar; with 8 features, 1 false positive would not be surprising.")
    fig, ax = plt.subplots(figsize=(9, 7))
    ic.set_index("feature")["IC_5d"].sort_values().plot.barh(ax=ax, color="steelblue")
    ax.set_title("Spearman IC with next-5d NG1 roll-adjusted return")
    ax.axvline(0, c="k", lw=.5)
    plt.tight_layout(); plt.savefig(FIG_DIR + "ic_bar.png", dpi=120); plt.close()

    # ------------------------------------------------------------------ strategies
    section("2. STRATEGIES")
    print("A: rule-based composite (signs fixed a priori, nothing fitted)")
    print("C: strategy A blended with 60-day trend (equal risk weights)")
    print("B: walk-forward Ridge on the 7 model features, quarterly refit, 5-day purge")
    sig_a = rule_based_signal(F)

    pred_ridge = walk_forward_predictions(F, MODEL_FEATURES, H)
    sig_ridge = prediction_to_signal(pred_ridge)

    d = pd.concat([pred_ridge, F["fwd5"]], axis=1).dropna()
    d = d[d.index >= OOS]
    print(f"OOS Spearman IC of Ridge vs fwd 5d return: {spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0]:+.3f} "
          f"(sign hit-rate {(np.sign(d.iloc[:, 0]) == np.sign(d.iloc[:, 1])).mean():.3f}, n={len(d)})")

    # Strategy C: blend the fundamental composite with plain 60-day trend, risk-balanced.
    # Weights are equal and fixed up front. Caveat: I had already seen that trend did
    # well in this sample, so C is a diversification idea, not a clean out-of-sample claim.
    trend = np.sign(F["mom_60"]).ewm(span=10).mean()
    sig_c = blend_signals([sig_a, trend])

    ones = pd.Series(1.0, index=F.index)
    strats = {
        "A: rule composite": run_backtest(ret, sig_a, OOS),
        "C: fundamentals+trend": run_backtest(ret, sig_c, OOS),
        "B: Ridge WF": run_backtest(ret, sig_ridge, OOS),
        "Buy&hold NG1": run_backtest(ret, ones, OOS),
        "Short NG1": run_backtest(ret, -ones, OOS),
        "TS momentum 60d": run_backtest(ret, np.sign(F["mom_60"]), OOS),   # simple trend benchmark
    }

    section(f"3. RESULTS - out-of-sample {OOS} -> {F.index.max().date()} "
            f"(net of {config.TC_BPS:.0f}bp/unit turnover, {config.TARGET_VOL:.0%} vol target)")
    print(summarise(strats).round(3).to_string())

    section("3b. Strategy A on the full usable sample (nothing fitted, so all of it is out-of-sample)")
    start_full = F.dropna().index.min()
    print(summarise({"A: rule composite": run_backtest(ret, sig_a, start_full),
                     "Buy&hold NG1": run_backtest(ret, ones, start_full)}).round(3).to_string())

    section("3c. Sharpe by calendar year (OOS)")
    yearly = pd.DataFrame({n: net.groupby(net.index.year).apply(lambda x: x.mean() / x.std() * np.sqrt(252))
                           for n, (net, _) in strats.items()})
    print(yearly.round(2).to_string())

    section("3d. Sharpe by season (OOS): winter = Nov-Mar, summer = Jun-Sep")
    print(pd.DataFrame({"winter": sharpe_by_group(strats, [11, 12, 1, 2, 3]),
                        "summer": sharpe_by_group(strats, [6, 7, 8, 9])}).round(2).to_string())

    # ------------------------------------------------------------------ ablation
    section("4. DATASET ABLATION - does combining datasets help? (Ridge walk-forward, OOS)")
    g = {k: v for k, v in FEATURE_GROUPS.items() if k != "composite"}
    configs = {
        "all 7 features": MODEL_FEATURES,
        "price/curve only": g["price/curve"],
        "weather only": g["weather"],
        "storage only": g["storage"],
        "positioning only": g["positioning"],
        "all minus price/curve": [c for c in MODEL_FEATURES if c not in g["price/curve"]],
        "all minus weather": [c for c in MODEL_FEATURES if c not in g["weather"]],
        "all minus storage": [c for c in MODEL_FEATURES if c not in g["storage"]],
        "all minus positioning": [c for c in MODEL_FEATURES if c not in g["positioning"]],
    }
    ablation = {}
    for name, feats in configs.items():
        pred = walk_forward_predictions(F, feats, H)
        net, pos = run_backtest(ret, prediction_to_signal(pred), OOS)
        d = pd.concat([pred, F["fwd5"]], axis=1).dropna()
        d = d[d.index >= OOS]
        s = performance_stats(net, pos)
        ablation[name] = dict(IC=spearmanr(d.iloc[:, 0], d.iloc[:, 1])[0], sharpe=s["sharpe"],
                              ann_ret=s["ann_ret"], max_dd=s["max_dd"])
    print(pd.DataFrame(ablation).T.round(3).to_string())

    # ------------------------------------------------------------------ cost sensitivity
    section("5. COST SENSITIVITY (OOS Sharpe)")
    for bps in [0, 5, 10, 20]:
        a = performance_stats(*run_backtest(ret, sig_a, OOS, tc_bps=bps))["sharpe"]
        r = performance_stats(*run_backtest(ret, sig_ridge, OOS, tc_bps=bps))["sharpe"]
        print(f"  cost {bps:>2}bp:  A {a:+.2f}   Ridge {r:+.2f}")

    # ------------------------------------------------------------------ attribution
    section("6. SIGNAL ATTRIBUTION - which leg of strategy A earns anything? (Sharpe, net)")
    start_full = F.dropna().index.min()
    attr = {}
    for leg in LEG_NAMES:
        alone_full = performance_stats(*run_backtest(ret, single_leg_signal(F, leg), start_full))["sharpe"]
        net_oos, pos_oos = run_backtest(ret, single_leg_signal(F, leg), OOS)
        alone_oos = performance_stats(net_oos, pos_oos)["sharpe"]
        p_oos = bootstrap_sharpe_pvalue(net_oos)
        rest = [x for x in LEG_NAMES if x != leg]
        drop_oos = performance_stats(*run_backtest(ret, rule_based_signal(F, use=rest), OOS))["sharpe"]
        attr[leg] = {"alone_full": alone_full, "alone_oos": alone_oos, "p_boot_oos": p_oos, "composite_without_oos": drop_oos}
    print(pd.DataFrame(attr).T.round(3).to_string())
    print("Caution: picking legs AFTER seeing this table would be in-sample selection, so the "
          "composite keeps all four legs.")
    print("(composite with all four legs, OOS: "
          f"{performance_stats(*run_backtest(ret, sig_a, OOS))['sharpe']:.3f})")

    # ------------------------------------------------------------------ robustness
    section("7. ROBUSTNESS - strategy A OOS Sharpe vs smoothing span (is the result a knife-edge?)")
    rows = {}
    for span in [1, 3, 5, 10, 20]:
        st = performance_stats(*run_backtest(ret, rule_based_signal(F, span=span), OOS))
        rows[f"EMA span {span}"] = {"sharpe": st["sharpe"], "max_dd": st["max_dd"], "turnover_pa": st["turnover_pa"]}
    print(pd.DataFrame(rows).T.round(3).to_string())

    # ------------------------------------------------------------------ equity curves
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, (net, _) in strats.items():
        core = name.startswith(("A", "B"))
        ax.plot(net.cumsum().index, net.cumsum().values, label=name,
                lw=1.6 if core else 1, ls="-" if core else "--")
    ax.axhline(0, c="k", lw=.5)
    ax.legend(fontsize=8)
    ax.set_title(f"Cumulative log P&L (net, {config.TARGET_VOL:.0%} vol target)")
    plt.tight_layout(); plt.savefig(FIG_DIR + "equity.png", dpi=120); plt.close()

    # drawdown + rolling Sharpe for the main strategies
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for name in ["A: rule composite", "C: fundamentals+trend", "Buy&hold NG1"]:
        net = strats[name][0]
        eq = net.cumsum()
        axes[0].plot(eq.index, (eq - eq.cummax()).values, label=name)
        rs = rolling_sharpe(net)
        axes[1].plot(rs.index, rs.values, label=name)
    axes[0].set_title("Drawdown (log P&L)"); axes[0].legend(fontsize=8)
    axes[1].set_title("Rolling 6-month Sharpe"); axes[1].axhline(0, c="k", lw=.5)
    plt.tight_layout(); plt.savefig(FIG_DIR + "risk.png", dpi=120); plt.close()
    print("\nSaved figures to results/figures/ (ic_bar, equity, risk)")


if __name__ == "__main__":
    main()
