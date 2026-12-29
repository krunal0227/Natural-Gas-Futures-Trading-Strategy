"""Central place for every tunable setting, so nothing is hard-coded deep inside the logic."""

DATA_DIR = "data/"
RESULTS_DIR = "results/"

# How many calendar days to push each dataset forward before it is allowed to be used.
# This is what keeps the backtest free of look-ahead bias:
#   weather      -> a day's HDD/CDD is only known once the day is over
#   inventory    -> EIA storage report comes out Thursday morning, before the close, so no lag
#   positioning  -> CFTC data is "as of Tuesday" but only published on Friday afternoon
LAG_WEATHER_DAYS = 1
LAG_INVENTORY_DAYS = 0
LAG_POSITIONING_DAYS = 3

# Trading / backtest settings
HORIZON = 5            # we try to predict the next 5 trading days of returns
TC_BPS = 5.0           # cost per unit of turnover in basis points (tick size + a bit of slippage)
TARGET_VOL = 0.20      # every strategy is scaled to ~20% annualised volatility so they are comparable
MAX_LEVERAGE = 2.0     # hard cap on the vol-scaling multiplier
OOS_START = "2021-01-01"   # walk-forward models are only evaluated from this date

RANDOM_SEED = 7
