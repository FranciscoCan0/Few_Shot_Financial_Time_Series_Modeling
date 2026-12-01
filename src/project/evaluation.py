"""Benchmarks, portfolio returns and performance metrics (Wood et al., 2023: Section 2,
Eq. 2; benchmarks and metrics as in Section 4).

Everything works on a positions table with one row per (ticker, date):
    ticker, date, next_date, position, target, sigma
where `position` z_t is in [-1, 1], `target` is the vol-scaled next-day return
sigma_tgt / sigma_t * r_{t+1} and next_date is the day that return is earned.

    pos = benchmark_positions(arrays, rows)            # long, tsmom, macd for those rows
    daily = portfolio_returns(pos, "macd")             # one return per next_date
    metrics(daily)                                     # Sharpe, return, vol, drawdown
"""
import numpy as np
import pandas as pd

BENCHMARKS = ["long", "tsmom", "macd"]


def macd_response(y):
    """phi(y) = y exp(-y^2 / 4) / 0.89: strongest position at |y| = sqrt(2), fading for
    extreme signals (Baz et al., 2015, used by the paper's MACD benchmark)."""
    return y * np.exp(-y ** 2 / 4) / 0.89


def benchmark_positions(arrays, rows):
    """The three benchmark positions for the given rows of the arrays file:
      long   z = 1
      tsmom  z = sign of the past year's return (sign of ret_252)
      macd   z = average of phi(MACD signal) over the three (short, long) pairs
    Returns a positions table with columns long, tsmom, macd."""
    cols = list(arrays["input_columns"])
    x = arrays["inputs"][rows]
    macd = [i for i, c in enumerate(cols) if c.startswith("macd_")]
    return pd.DataFrame({
        "ticker": arrays["tickers"][arrays["ticker_id"][rows]],
        "date": arrays["date"][rows],
        "next_date": arrays["next_date"][rows],
        "target": arrays["target"][rows],
        "sigma": arrays["sigma"][rows],
        "long": 1.0,
        "tsmom": np.sign(x[:, cols.index("ret_252")]),
        "macd": macd_response(x[:, macd]).mean(axis=1),
    })


def asset_costs(mcfg, multiplier=1.0):
    """ticker -> one-way cost as a fraction of notional: the costs.tiers bp in model.json
    (the proposal's Table 1) / 1e4, times `multiplier` (0.5, 1, 2 for the robustness grid)."""
    return pd.Series({t: tier["bp"] * multiplier / 1e4
                      for tier in mcfg["costs"]["tiers"].values() for t in tier["tickers"]})


def asset_tiers(mcfg):
    """ticker -> cost tier name (equity, bonds, fx, energy_metals, ags, thin)."""
    return pd.Series({t: name for name, tier in mcfg["costs"]["tiers"].items()
                      for t in tier["tickers"]})


def turnover(pos, column="position", vol_target=0.15):
    """Turnover per row (proposal Eq. 3): sigma_tgt * |z_t / sigma_t - z_{t-1} / sigma_{t-1}|
    with sigma annualised; a ticker's first row pays for opening its position. Index
    aligned with `pos`."""
    p = pos.sort_values(["ticker", "date"])
    lev = p[column] / (p["sigma"] * np.sqrt(252))
    return vol_target * lev.groupby(p["ticker"]).diff().abs().fillna(lev.abs())


def daily_costs(pos, column="position", cost=0.0, vol_target=0.15, pre_2005_multiplier=1.0):
    """Daily portfolio cost, earned on next_date: the equal-weighted average over the assets
    trading that day of c_i * turnover (Eq. 5). `cost` is one number for every asset or a
    Series ticker -> cost (asset_costs); trades dated before 2005 pay pre_2005_multiplier x."""
    p = pos.sort_values(["ticker", "date"])
    if isinstance(cost, pd.Series):
        c = p["ticker"].map(cost)
        if c.isna().any():
            raise ValueError(f"no cost for tickers {sorted(p['ticker'][c.isna()].unique())}")
    else:
        c = pd.Series(float(cost), index=p.index)
    if pre_2005_multiplier != 1:
        c = c.where(p["date"] >= pd.Timestamp("2005-01-01"), c * pre_2005_multiplier)
    return (c * turnover(p, column, vol_target)).groupby(p["next_date"]).mean().sort_index()


def portfolio_returns(pos, column="position", cost=0.0, vol_target=0.15,
                      pre_2005_multiplier=1.0):
    """Daily portfolio return, earned on next_date (Eq. 2 / proposal Eq. 5): the
    equal-weighted average over the assets trading that day of z_t * sigma_tgt / sigma_t *
    r_{t+1}, minus daily_costs when cost is not 0. The paper uses cost = 0."""
    p = pos.sort_values(["ticker", "date"])
    ret = (p[column] * p["target"]).groupby(p["next_date"]).mean().sort_index()
    if np.any(np.asarray(cost) != 0):
        ret = ret - daily_costs(p, column, cost, vol_target, pre_2005_multiplier)
    return ret.rename(column)


def cost_drag(gross, costs, vol_target=0.15):
    """Annual return lost to costs, at the leverage that gives the gross strategy
    `vol_target` volatility (the scale every table reports returns at)."""
    scale = vol_target / (gross.std() * np.sqrt(252))
    return costs.reindex(gross.index, fill_value=0).mean() * 252 * scale


def break_even(gross, costs, other_gross=None, other_costs=None, hi=1e3):
    """The multiplier k on `costs` at which the net Sharpe of gross - k * costs falls to 0,
    or to the net Sharpe of other_gross - k * other_costs (e.g. TSMOM paying the same cost
    table) when given. 0 if it is already below at k = 0, NaN if it stays above up to `hi`."""
    from scipy.optimize import brentq

    def sharpe(d):
        return d.mean() / d.std()

    def gap(k):
        s = sharpe(gross - k * costs.reindex(gross.index, fill_value=0))
        if other_gross is None:
            return s
        return s - sharpe(other_gross - k * other_costs.reindex(other_gross.index,
                                                                 fill_value=0))
    if gap(0) <= 0:
        return 0.0
    if gap(hi) > 0:
        return np.nan
    return brentq(gap, 0, hi)


def rescale(daily, vol_target=0.15):
    """Scale a daily return series to `vol_target` annual volatility over its whole history
    (the paper's reporting convention; ex post, so for display and comparison only)."""
    return daily * vol_target / (daily.std() * np.sqrt(252))


def drawdown(daily):
    """Drawdown of the cumulative (summed) returns from their running peak, <= 0."""
    wealth = daily.cumsum()
    return wealth - wealth.cummax()


def metrics(daily):
    """Annualised Sharpe ratio, return and volatility, and maximum drawdown."""
    ann_ret, ann_vol = daily.mean() * 252, daily.std() * np.sqrt(252)
    return pd.Series({"sharpe": ann_ret / ann_vol if ann_vol > 0 else np.nan,
                      "annual_return": ann_ret, "annual_vol": ann_vol,
                      "max_drawdown": drawdown(daily).min(), "days": len(daily)})


def compare(daily_by_strategy, periods=None, vol_target=0.15):
    """Metrics table for several strategies (dict name -> daily returns), each rescaled to
    `vol_target`, over the whole sample and optional periods {name: (start, end)}."""
    periods = {"all": (None, None), **(periods or {})}
    rows = {}
    for name, daily in daily_by_strategy.items():
        for period, (a, b) in periods.items():
            d = rescale(daily.loc[a:b], vol_target)
            rows[(name, period)] = metrics(d)
    return pd.DataFrame(rows).T.rename_axis(["strategy", "period"])


def forecast_scores(pred, quantiles=None):
    """Forecast quality on the scored test days: Gaussian negative log-likelihood (X-Trend-G,
    columns mu, sigma_forecast) and quantile (pinball) loss (X-Trend-Q, columns q_0 ...)."""
    out, y = {}, pred["target"].to_numpy()
    if {"mu", "sigma_forecast"} <= set(pred.columns):
        mu, s = pred["mu"].to_numpy(), pred["sigma_forecast"].to_numpy()
        out["gaussian_nll"] = np.mean(np.log(s) + 0.5 * ((y - mu) / s) ** 2
                                      + 0.5 * np.log(2 * np.pi))
        out["share_within_1_sigma"] = np.mean(np.abs(y - mu) <= s)   # ~0.68 if calibrated
    qcols = [c for c in pred.columns if c.startswith("q_")]
    if qcols and quantiles is not None:
        err = y[:, None] - pred[qcols].to_numpy()
        eta = np.asarray(quantiles)
        out["quantile_loss"] = np.maximum(eta * err, (eta - 1) * err).mean()
    return pd.Series(out, dtype=float)
