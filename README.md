# Natural Gas Futures Trading Strategy

Can weather, gas storage, trader positioning and the shape of the futures curve predict the returns of front-month Natural Gas futures well enough to trade? This repo is my attempt to answer that, and, just as importantly, to answer it *honestly*.

The short version: **no strategy I built is statistically distinguishable from luck, and the one signal that looks real, the storage surprise, is only borderline.** What I'm proud of in this project is the process: I found two data problems that would have silently corrupted any model, built the pipeline so look-ahead bias is caught by unit tests instead of assumed away, and reported a negative result as it came out.

![Equity curves](results/figures/equity.png)

## Contents

1. [What I was given](#1-what-i-was-given)
2. [The problem](#2-the-problem)
3. [How I figured it out](#3-how-i-figured-it-out)
4. [Background: what moves natural gas](#4-background-what-moves-natural-gas)
5. [Features](#5-features)
6. [Avoiding look-ahead bias](#6-avoiding-look-ahead-bias)
7. [Strategies](#7-strategies)
8. [Backtest and evaluation method](#8-backtest-and-evaluation-method)
9. [Results](#9-results)
10. [What I conclude](#10-what-i-conclude)
11. [Limitations](#11-limitations)
12. [Project structure](#12-project-structure)
13. [How to run](#13-how-to-run)
14. [Possible next steps](#14-possible-next-steps)
15. [Glossary](#15-glossary)

---

## 1. What I was given

Five CSV files covering four kinds of information about the US natural gas futures market. They are all in the [`data/`](data) folder.

| File | What is in it | Rows | Period | Frequency |
|---|---|---|---|---|
| `Natural_Gas_Data_prices.csv` | Settlement prices of **NG1** (nearest-expiry futures contract) and **NG2** (next expiry). Price range about $1.48 to $9.68 per MMBtu. | 1,621 (6 empty holiday rows) | Jan 2018 to May 2024 | Daily, business days |
| `inventory.csv` | Natural gas held in US storage, in billion cubic feet (BCF), recorded weekly. Every date is a Thursday, which is the day the EIA publishes its storage report. | 6,708 rows, of which only 333 have data (the rest are blank) | Jan 2018 to May 2024 | Weekly |
| `Natural_Gas_Data_positioning.csv` | Net futures positions of market participants from the CFTC report: Producers, Swaps, Managed Money (hedge funds), Other Reportable, Non-reportable, plus the total and each group's percentage share. | 334 | Jan 2018 to May 2024 | Weekly, every date a Tuesday |
| `HDD.csv` | Heating degree days: how cold it was (drives winter heating demand). Values 0 to 47, average 12.2. | 2,350 | Jan 2018 to Jun 2024 | Daily, every calendar day |
| `CDD.csv` | Cooling degree days: how hot it was (drives summer power demand). Values 0 to 15, average 3.4. | 2,350 | Jan 2018 to Jun 2024 | Daily, every calendar day |

So: two price series, one storage series, one positioning dataset with several participant groups, and two weather series. Nothing else: no volumes, no bid/ask quotes, no weather *forecasts*, and no analyst expectations for the storage number.

## 2. The problem

**Goal:** use this data to build a trading strategy on Natural Gas futures, and find out whether it genuinely works.

That breaks into four questions:

1. **Features.** What can I derive from the four datasets that plausibly tells me something about future price moves, and can I combine datasets into something stronger than any one alone?
2. **Strategy.** Can I turn those features into a trading rule or model that makes money *after* trading costs?
3. **Honest evaluation.** Is any profit real, or just luck, overfitting or a bug in how the test was run?
4. **Comparison.** Does a fitted machine-learning model beat a simple rule built from market logic?

Why this is hard, and why I treated the evaluation as the real problem:

* The data is small: about 1,200 usable daily observations, six winters.
* Gas returns are extremely noisy (daily volatility around 4%), so real signals are faint.
* Backtests of noisy data are very easy to make look good by accident: tune enough knobs, peek at the future, ignore costs, and you will find a "strategy".
* The files have quirks (see below) that quietly break naive analysis.

So I defined success not as "a nice equity curve" but as **"a result I can defend if someone tries to pick it apart."**

## 3. How I figured it out

This is the thinking behind the design, in the order it happened.

### Step 1: Look at every file before modelling anything

The first thing I did was open each file, check date ranges, missing values and what the numbers look like, and ask "does this match what the file claims to be?" That turned up three problems.

**Problem 1: the "inventory" file is not an inventory.** By its name it should be total gas in storage, but the numbers don't behave like a stock level:

* The values average about 0 (mean -1.3 BCF) and range from -359 to +129.
* They are strongly seasonal: the monthly average is about -141 in January and -155 in February, then turns positive in April and peaks at around +90 in May-June, before falling again through December (-88).

A stock level can't go negative, and it wouldn't swing around zero by season. These are weekly *net changes*: injections (positive) and withdrawals (negative). That matters because any model that treats it as a level would learn nonsense. I rebuilt the logic around flows and measured the **surprise** versus the same week in previous years.

**Problem 2: NG1 is a spliced series, with fake returns at contract expiry.** Futures contracts expire monthly. "NG1" is the nearest contract, so on the first day after an expiry NG1 suddenly starts showing what used to be NG2. If you compute returns from NG1 naively, those jumps look like price moves, but they're just a change of contract. I confirmed it by testing, for each month-end, whether today's NG1 is closer to yesterday's NG2 than to yesterday's NG1. It happened in 73 of about 77 months. I corrected those days by using `NG1_today / NG2_yesterday - 1`, the return of the contract that actually became the front month. The effect: days with moves above 10% fell from 49 to 36, and daily volatility from 4.28% to 3.97%.

**Problem 3: the datasets are published at different times.** The weekday patterns in the dates gave this away: inventory is always Thursday (EIA release day, before the market closes), positioning is always Tuesday (but the CFTC only publishes it on Friday afternoon), and weather for a day is only complete once the day ends. If I treat all of them as "known on the date stamped", I would be trading on information nobody had yet. I assigned each dataset a lag: weather +1 day, positioning +3 days, storage 0.

Smaller cleanups: dropped the empty rows in the inventory file and the six holiday rows with no price.

### Step 2: Decide what "predictable" would even look like

Gas is seasonal and weather-driven, so raw levels are misleading. A 100 BCF withdrawal in January is ordinary; the same number in April is huge. That led to the core design idea of the project: **use surprises, not levels.** For weather, storage and the curve, I compare today's reading with the same calendar slot in *previous years only*.

### Step 3: Keep the feature list short and explainable

My first instinct was to generate a large pile of variants: many windows, differences, interaction terms. I decided against it. With about 1,200 observations, every extra feature is another chance to find a false pattern, and I wouldn't be able to explain most of them in an interview or to myself. I ended up with **eight features, each with one reason to exist** (section 5), and for each I check the result before drawing any conclusion.

### Step 4: Build two kinds of strategy on purpose

* A **rule-based** strategy where I choose every sign from market logic *before* looking at returns and fit nothing. With no parameters to tune, the entire history is a fair out-of-sample test, which is exactly what makes it hard to fool myself.
* A **fitted** model (walk-forward Ridge regression), as the "let the data decide" comparison.

If the fitted model beat the simple rule, that would say something about hidden structure. If it lost, it would say the data is too thin for fitting. (It lost.)

### Step 5: Evaluate as if I were trying to prove myself wrong

* A strictly out-of-sample window (2021 onward) for the fitted model.
* A one-day execution lag, transaction costs, and volatility targeting so strategies are comparable.
* A bootstrap significance test, because the question is not "did it make money" but "could noise have made this much money".
* Breakdowns by year and season, each signal alone, and removing each dataset in turn.
* Unit tests that deliberately try to catch look-ahead bias.

### Step 6: Read the result without spin

After all that, the answer is "no reliable edge". Rather than keep tuning until something worked (which would have produced a good-looking, meaningless result), I left it and wrote down what the evidence actually says, including the weak points (section 11).

## 4. Background: what moves natural gas

* **Weather.** Cold winters raise heating demand, hot summers raise power-plant demand for cooling. Measured as heating and cooling degree days (HDD, CDD).
* **Storage.** Gas is injected into underground storage in spring and summer and withdrawn in winter. Each Thursday the EIA reports the weekly change. A bigger-than-normal injection means a looser market, which is bearish for price.
* **Positioning.** The CFTC publishes what hedge funds, producers and swap dealers hold. Very crowded speculative positions tend to unwind.
* **The futures curve.** The price gap between NG1 and NG2 reflects the market's view of the storage balance. A steep upward curve (contango) can signal oversupply.

## 5. Features

Eight features. The right-hand columns show what each one actually did: its Spearman rank correlation (information coefficient, IC) with the next 5-day return, and a t-statistic computed on non-overlapping 5-day windows so overlapping returns don't inflate significance.

| Feature | What it measures | Why it should matter | IC (5d) | t-stat |
|---|---|---|---|---|
| `carry_z` | NG2/NG1 price ratio, z-scored over about 6 months | steep contango hints at oversupply | +0.06 | 0.98 |
| `mom_60` | return over the last 60 trading days | trend persistence | +0.04 | 0.62 |
| `px_z_252` | price compared with its own 1-year range | mean reversion after big moves | +0.07 | 1.21 |
| `wx_surprise_z` | 3-week HDD+CDD minus the same-date average of prior years | colder winters and hotter summers both burn more gas | +0.03 | 0.16 |
| `surp_z` | this week's storage injection minus the same-week average of prior years | a bigger injection means a looser market | -0.07 | -0.94 |
| `surp_8w` | that same surprise summed over 8 weeks | a surplus or deficit that keeps building matters more than one week | **-0.11** | **-1.78** |
| `mm_z52` | managed-money net position, 1-year z-score | crowded speculative length tends to unwind | +0.01 | 0.37 |
| `fund_score` | `wx_surprise_z - surp_z` | net tightness; the one cross-dataset feature | +0.06 | 0.85 |

How to read it: **no feature reaches |t| > 2.** The strongest is the 8-week storage surprise, and it has the economically sensible sign (bigger-than-normal injections precede weaker prices). The price features are weak and unstable: for `mom_60` and `px_z_252` the correlation's sign agrees with the full-sample sign in only a third of calendar years.

How the cross-dataset idea works: `fund_score` is weather demand surprise minus storage supply surprise, i.e. net tightness. I list it in the table but do not feed it to the model, because it is just a sum of two features the model already has.

![Feature information coefficients](results/figures/ic_bar.png)

## 6. Avoiding look-ahead bias

Look-ahead bias means using information that wasn't available at the time of the trade. It is the most common way a backtest lies, so I handled it in several independent ways:

* **Publication lags** (in `src/config.py`): weather +1 day, CFTC positioning +3 days (Tuesday data used only from Friday), storage 0 days.
* **Seasonal norms use prior years only.** The "normal" for a given week excludes the current year and everything after it.
* **Execution lag.** A signal computed at the close of day *t* earns the return of day *t+1*, never day *t*.
* **Walk-forward model.** Ridge refits every quarter on an expanding window, with a purge gap (the target is the next 5 days of returns, so neighbouring days overlap) and scales features using training data only.
* **Unit tests** (`tests/test_no_lookahead.py`):
  * cut the history at mid-2022, rebuild every feature, and check that no earlier value changes (a feature that peeked at the future would fail this);
  * check that seasonal norms never include the current year;
  * check that a "cheating" signal that copies today's return earns nothing, because of the execution lag;
  * check that roll adjustment really reduces extreme days.

## 7. Strategies

All positions are scaled to a 20% annualised volatility target (leverage capped at 2x) and charged 5 basis points per unit of turnover.

**Strategy A: rule-based composite.** The average of four signals, each clipped at +/-3 and oriented so positive means bullish:

| Leg | Sign | Reasoning |
|---|---|---|
| weather surprise | + | abnormal weather means more gas burned |
| storage surprise | - | bigger injection means a looser market |
| managed-money z-score | - | crowded speculative length is a contrarian sell |
| carry z-score | - | steep contango hints at oversupply |

I chose the signs from market logic before looking at any returns and nothing is fitted. The score is smoothed with a 5-day exponential average so positions don't flip daily.

**Strategy C: A blended with trend.** An equal-risk blend of strategy A and a 60-day trend signal, on the idea that fundamentals and trend are different sources of return. Caveat: I had already seen that trend did well in this sample before choosing the blend, so C is a diversification idea, not a clean out-of-sample claim.

**Strategy B: walk-forward Ridge regression.** A deliberately simple fitted model: heavily shrunk linear regression on seven features, predicting the next 5-day return, refit quarterly from 2021. I use a linear model because its behaviour can be inspected, which matters with this little data.

**Benchmarks.** Buy-and-hold NG1, short NG1, and 60-day time-series momentum, all under the same volatility targeting and costs.

## 8. Backtest and evaluation method

* **Out-of-sample window:** January 2021 to May 2024 (about 858 trading days). Strategy A has no fitted parameters, so I also report it over the full usable sample from mid-2019.
* **Costs:** 5 bp per unit of turnover, with a sensitivity test from 0 to 20 bp.
* **Significance:** a block-bootstrap p-value for every Sharpe ratio. I demean the returns so the true Sharpe is zero, resample in 10-day blocks (to keep volatility clustering), and count how often noise produces a Sharpe at least as large as the real one. Returns here are fat-tailed, so I preferred this to a normal-theory t-test.
* **Breakdowns:** by calendar year and by season (winter = Nov-Mar, summer = Jun-Sep).
* **Diagnostics:** signal attribution (each leg of A on its own), a dataset ablation for the Ridge model, and a smoothing-span check.

## 9. Results

Out-of-sample, January 2021 to May 2024, net of costs, every strategy volatility-targeted:

| Strategy | Ann. return | Ann. vol | Sharpe | Max drawdown | Calmar | Bootstrap p |
|---|---|---|---|---|---|---|
| A: rule composite | 1.0% | 7.4% | 0.14 | -12% | 0.09 | 0.39 |
| C: A + 60d trend | 2.9% | 11.4% | 0.25 | -14% | 0.21 | 0.31 |
| B: Ridge (walk-forward) | -9.4% | 15.9% | -0.59 | -53% | -0.18 | 0.87 |
| Buy & hold NG1 | 2.1% | 20.9% | 0.10 | -67% | 0.03 | 0.43 |
| Short NG1 | -2.3% | 20.9% | -0.11 | -66% | -0.04 | 0.57 |
| 60d trend following | 5.2% | 20.9% | 0.25 | -31% | 0.17 | 0.33 |

A note on the volatility column: the strategies *target* 20% volatility, but strategy A only reaches about 7%, because its average signal is well below full size. So its smaller drawdown is **not** a like-for-like win over buy-and-hold. Compare Sharpe and Calmar, which adjust for the risk taken: A and buy-and-hold are statistically indistinguishable (Sharpe 0.14 vs 0.10).

![Drawdown and rolling Sharpe](results/figures/risk.png)

**Strategy A over its full usable sample (mid-2019 to May 2024):** Sharpe 0.13 (bootstrap p = 0.37), against -0.17 for buy-and-hold over the same period.

**Sharpe by calendar year:**

| | 2021 | 2022 | 2023 | 2024 (to May) |
|---|---|---|---|---|
| A: rule composite | -0.03 | 0.93 | -0.70 | 0.03 |
| C: A + trend | 0.52 | 0.65 | -0.31 | 0.01 |
| B: Ridge | -2.27 | -0.34 | 0.86 | 0.15 |
| Buy & hold | 1.57 | 0.22 | -1.48 | -0.29 |

**Sharpe by season:** A scores 0.20 in winter and 1.14 in summer; buy-and-hold scores -1.26 in winter and 1.57 in summer. With about 3.5 years of data these seasonal numbers are noisy and I wouldn't lean on them.

**Cost sensitivity** (Sharpe of A at 0 / 5 / 10 / 20 bp): +0.16 / +0.14 / +0.12 / +0.08. A trades slowly (about 3 turns of full size a year), so costs barely matter for it. The trend benchmark turns over about 17 times a year.

**Signal attribution: each leg of A traded on its own (out-of-sample Sharpe):**

| Leg | Alone | Bootstrap p | Composite without this leg |
|---|---|---|---|
| weather | 0.27 | 0.30 | 0.07 |
| **storage** | **0.81** | **0.06** | -0.08 |
| positioning | -0.21 | 0.66 | 0.34 |
| curve | -0.09 | 0.56 | 0.21 |

For reference, the full four-leg composite has Sharpe 0.14.

**Smoothing check on A (Sharpe by EMA span):** 1 day 0.02, 3 days 0.07, 5 days (my default) 0.14, 10 days 0.26, 20 days 0.36. Slower smoothing looks better and cuts turnover, but I fixed the default before seeing this and did not change it, because scanning a grid on the same sample risks overfitting.

**Ridge dataset ablation (out-of-sample Sharpe):** all features -0.59; price/curve only -0.88; weather only -0.59; storage only -0.25; positioning only -0.60. No subset made the model profitable, and removing storage made it worse (-0.86). The out-of-sample IC of the full Ridge model is -0.13.

## 10. What I conclude

1. **No strategy is statistically significant.** Every bootstrap p-value is far above 0.05, so I can't claim an edge.
2. **The storage surprise is the one signal that looks real.** It has the strongest information coefficient with the correct sign, the storage leg alone has an out-of-sample Sharpe of 0.81 (p about 0.06), and removing it from the composite hurts most. That is suggestive, not proof, and the p-value isn't corrected for having looked at several legs.
3. **The composite does not beat simple alternatives on a risk-adjusted basis.** A is statistically tied with buy-and-hold on Sharpe, and the plain 60-day trend rule earns the same Sharpe as the blend (0.25).
4. **The fitted model failed.** The Ridge model has a negative out-of-sample information coefficient and lost money. With about 1,200 usable observations, six winters, a very noisy target and a regime change around the 2021-22 price spike, relationships learned in 2019-2020 did not carry forward. I kept this result in on purpose: a failed baseline is information.
5. **Results swing hard between years.** Strategy A's Sharpe goes from +0.93 in 2022 to -0.70 in 2023, so any single-period number deserves skepticism.
6. **I did not drop the weak legs afterwards.** Positioning and curve look useless in the attribution table, but removing them now would be in-sample selection, so the composite keeps all four. Testing that idea properly would need data I haven't looked at.

## 11. Limitations

* **Weather is realised, not forecast.** Gas trades on forecast changes and on analysts' consensus for the storage number, neither of which is in this data. I suspect that is where the real signal lives, and it is the biggest gap.
* **Costs and rolls are approximations.** No bid/ask data, no volume-based roll rule, no margin or financing costs. The roll adjustment assumes I hold the contract that becomes the front month.
* **Calendar spreads were not backtested.** NG2 jumps to an unobserved contract at each roll, so spread returns can't be rebuilt from two continuous series.
* **Short sample and many comparisons.** About six years of data, and the attribution and smoothing checks are exploratory and not corrected for multiple testing.
* **Strategy C was chosen after seeing trend work** (section 7).
* **Different risk levels.** Strategy A runs at far lower volatility than the benchmarks (section 9), so read raw return and drawdown comparisons alongside Sharpe and Calmar.

## 12. Project structure

```
Natural-Gas-Futures-Trading-Strategy/
├── main.py                 # runs the whole pipeline and prints every table
├── src/
│   ├── config.py           # settings: publication lags, costs, vol target, OOS start
│   ├── data_loader.py      # CSV loading, roll detection, roll-adjusted returns
│   ├── features.py         # the eight features and seasonal helpers
│   ├── strategies.py       # rule-based legs, blend, walk-forward Ridge
│   └── backtest.py         # position sizing, costs, stats, bootstrap, rolling Sharpe
├── tests/
│   └── test_no_lookahead.py
├── data/                   # the five input CSVs
├── results/
│   ├── output.txt          # full console output of main.py
│   └── figures/            # equity.png, risk.png, ic_bar.png
├── requirements.txt
├── requirements-dev.txt    # pytest
└── LICENSE
```

Every function has a docstring explaining what it does and why, and the important lines (execution lag, purge gap, scaling on training data) carry inline comments.

## 13. How to run

```bash
git clone https://github.com/krunal0227/Natural-Gas-Futures-Trading-Strategy.git
cd Natural-Gas-Futures-Trading-Strategy
pip install -r requirements.txt

python main.py > results/output.txt     # about a minute

# optional: run the tests
pip install -r requirements-dev.txt
pytest -q
```

The data is already in `data/`. The script is seeded (`RANDOM_SEED` in `src/config.py`), so reruns reproduce the same numbers. Cost, volatility target and the out-of-sample start date are also set in `src/config.py`.

## 14. Possible next steps

* Add weather-model forecasts and the analyst storage consensus, and trade the *surprise versus expectation* instead of the surprise versus history.
* Build a multi-contract dataset (all months, not just the front two) to trade calendar spreads and the curve directly.
* Try regime-aware models that separate the winter withdrawal season from the summer injection season.
* Get a longer history so a fitted model gets a fair chance.

## 15. Glossary

* **NG1 / NG2:** the nearest and second-nearest natural gas futures contracts.
* **Contango / backwardation:** the later contract is dearer / cheaper than the nearer one.
* **Roll:** switching from an expiring contract to the next one.
* **HDD / CDD:** heating / cooling degree days, a measure of how far temperature is below / above a comfortable baseline.
* **BCF:** billion cubic feet, the unit of storage.
* **CFTC / COT:** the US futures regulator and its weekly Commitments of Traders report.
* **IC (information coefficient):** rank correlation between a signal and the subsequent return.
* **Sharpe ratio:** annualised return divided by annualised volatility.
* **Calmar ratio:** annualised return divided by maximum drawdown.
* **Walk-forward:** repeatedly fit on the past and test on the next unseen period.
* **Purge gap:** dropping training rows close to the test period so overlapping targets don't leak.
* **Block bootstrap:** resampling in consecutive chunks to preserve volatility clustering.

## License

MIT, see [LICENSE](LICENSE).
