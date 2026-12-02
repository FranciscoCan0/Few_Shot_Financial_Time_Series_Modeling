| Strategy | Form | Gross Sharpe | Net Sharpe | Net Sharpe 2018-2023 | Net annual return | Max drawdown | Turnover (x/yr) | Share long | Position std | Cost drag | Break-even (x base costs) | Break-even (uniform bp) | Break-even vs TSMOM (x base) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | cost-blind | 1.79 | 0.6 | -0.19 | 8.9% | -58.1% | 72.2 | 0.52 | 0.35 | 17.95% | 1.5 | 3.7 | 0.62 |
| Baseline (smoothed) | smoothed | 1.79 | 0.62 | -0.09 | 9.3% | -56.6% | 69.7 | 0.53 | 0.35 | 17.52% | 1.5 | 3.8 | 0.64 |
| X-Trend | cost-blind | 2.13 | 0.55 | 0.39 | 8.3% | -75.4% | 66.6 | 0.58 | 0.29 | 23.61% | 1.4 | 3.5 | 0.69 |
| X-Trend (smoothed) | smoothed | 2.06 | 0.65 | 0.7 | 9.8% | -66.3% | 57.2 | 0.59 | 0.28 | 21.10% | 1.5 | 3.8 | 0.73 |
| X-Trend-G | cost-blind | 1.83 | 0.34 | -0.17 | 5.1% | -123.4% | 56.2 | 0.57 | 0.24 | 22.40% | 1.2 | 3.2 | 0.52 |
| X-Trend-G (smoothed) | smoothed | 1.79 | 0.46 | 0.04 | 6.9% | -99.4% | 49.0 | 0.58 | 0.23 | 19.97% | 1.3 | 3.4 | 0.56 |
| X-Trend-Q | cost-blind | 1.54 | 0.15 | -0.45 | 2.2% | -111.3% | 51.0 | 0.57 | 0.22 | 20.95% | 1.1 | 2.8 | 0.33 |
| X-Trend-Q (smoothed) | smoothed | 1.43 | 0.28 | -0.25 | 4.2% | -80.6% | 40.5 | 0.58 | 0.21 | 17.30% | 1.2 | 3.1 | 0.3 |
| Baseline-TC (λ=1) | TC λ=1 | 0.95 | 0.72 | 0.47 | 10.8% | -38.0% | 30.8 | 0.67 | 0.67 | 3.46% | 4.1 | 10.6 | 0.0 |
| Baseline-TC (λ=2) | TC λ=2 | 0.99 | 0.87 | 0.48 | 13.0% | -33.9% | 18.6 | 0.73 | 0.66 | 1.86% | 8.0 | 19.1 | 0.0 |
| X-Trend-TC (λ=1) | TC λ=1 | 1.01 | 0.82 | 0.38 | 12.3% | -41.0% | 24.9 | 0.74 | 0.56 | 2.82% | 5.4 | 13.5 | 0.0 |
| X-Trend-TC (λ=2) | TC λ=2 | 0.98 | 0.9 | 0.58 | 13.5% | -38.4% | 12.3 | 0.83 | 0.6 | 1.26% | 11.7 | 31.9 | 0.0 |
| Long | benchmark | 0.8 | 0.78 | 0.53 | 11.7% | -50.1% | 5.7 | 1.0 | 0.0 | 0.42% | 29.1 | 75.1 | 0.0 |
| TSMOM | benchmark | 1.12 | 1.01 | 0.35 | 15.1% | -32.0% | 19.9 | 0.56 | 0.99 | 1.66% | 10.1 | 26.8 | nan |
| MACD | benchmark | 0.94 | 0.87 | 0.56 | 13.1% | -33.6% | 9.1 | 0.55 | 0.62 | 1.09% | 13.0 | 33.4 | 0.0 |

Base costs: one-way bp by asset class (configs/model.json costs.tiers). Returns scaled to 15% volatility. Break-even: the multiple of the base costs (or the uniform cost) at which net Sharpe falls to 0, or to TSMOM's paying the same costs (0 = already below at zero cost). Share long / position std: a model that is long (or short) on ~every day with little variation has collapsed to a fixed position, i.e. it is the Long benchmark (or its mirror).
