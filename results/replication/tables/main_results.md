## Main results

| Model | Loss | Context set | Sharpe 1995-2023 | Sharpe 2018-2023 | Annual return | Max drawdown |
|---|---|---|---|---|---|---|
| Baseline (no context) | Sharpe | none | 1.79 | 1.01 | 26.9% | -32.6% |
| X-Trend | Sharpe | CPD regimes, max 21 days, 10 contexts | 2.13 | 2.21 | 31.9% | -26.2% |
| X-Trend-G | Gaussian NLL + Sharpe | CPD regimes, max 21 days, 10 contexts | 1.83 | 1.34 | 27.5% | -30.7% |
| X-Trend-Q | Quantile + Sharpe | CPD regimes, max 21 days, 10 contexts | 1.54 | 1.25 | 23.1% | -39.7% |
| Long | - | - | 0.80 | 0.55 | 12.1% | -49.7% |
| TSMOM | - | - | 1.12 | 0.47 | 16.7% | -31.0% |
| MACD | - | - | 0.94 | 0.64 | 14.2% | -31.8% |

## Training settings and kept hyperparameters

| Model | Ensemble size | Settings tried per member | Mean epochs | Kept hidden_size | Kept dropout | Kept batch_size | Kept max_grad_norm |
|---|---|---|---|---|---|---|---|
| Baseline (no context) | 3 | 2 | 19.8 | 64: 9, 128: 9 | 0.4: 8, 0.3: 5, 0.5: 5 | 64: 11, 128: 7 | 1: 8, 100: 6, 0.01: 4 |
| X-Trend | 3 | 2 | 21.3 | 128: 12, 64: 6 | 0.3: 8, 0.5: 5, 0.4: 5 | 64: 13, 128: 5 | 1: 8, 100: 5, 0.01: 5 |
| X-Trend-G | 3 | 2 | 24.2 | 64: 10, 128: 8 | 0.4: 8, 0.5: 7, 0.3: 3 | 64: 12, 128: 6 | 1: 8, 100: 6, 0.01: 4 |
| X-Trend-Q | 3 | 2 | 25.0 | 64: 9, 128: 9 | 0.5: 7, 0.4: 7, 0.3: 4 | 64: 11, 128: 7 | 1: 8, 100: 6, 0.01: 4 |

Returns scaled to 15% annual volatility, transaction cost 0. Expanding windows: train from 1990, test in 5-year blocks from 1995 to 2023. Adam, learning rate 0.001, at most 100 epochs, early stopping after 10 epochs without a better validation loss, batches per epoch capped at: 300. Paper setting: ensemble of 10, 10 settings tried per member. Kept hyperparameters are value: number of kept models over all windows; search space {'dropout': [0.3, 0.4, 0.5], 'hidden_size': [64, 128], 'batch_size': [64, 128], 'max_grad_norm': [0.01, 1.0, 100.0]}.
