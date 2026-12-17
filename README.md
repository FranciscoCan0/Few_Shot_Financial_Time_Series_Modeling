# Few-Shot Financial Time Series Modeling

Replication of [X-Trend (Wood et al., 2023)](https://arxiv.org/abs/2310.10500): a trend-following model for futures that
looks at a "context set" of past regimes from other assets before taking a position.
We use daily front-month prices for 50 futures from WRDS (Datastream), 1990-2025 (49 have
enough history to use), backtest out of sample from 1995, and compare against Long, TSMOM
and MACD benchmarks. The extension asks whether X-Trend's edge survives realistic
transaction costs.

Team Members: Cole Pridgen, Francisco Canova, Noah Apteker

**In short** (details in [Results](#results)):

- **Replication.** Before costs the paper's ranking holds on our data: X-Trend (Sharpe 2.13,
  1995-2023) > Baseline (1.79) > TSMOM / MACD / Long (1.12 at best). The levels are below
  the paper's, and X-Trend-Q falls below the Baseline, where in the paper it beats it
  ([comparison](#replication-before-costs)).
- **Extension.** At realistic costs the cost-blind X-Trend nets a Sharpe of 0.55, below TSMOM
  (1.01). Training with costs in the loss lifts it to 0.93 (λ = 3), which beats the
  smoothing control (0.65) but still falls short of TSMOM over 1995-2023.

> **Caveat: the replication and the extension use different context sets and budgets.**
> The replication (cost-blind) runs use **10** CPD contexts, 3 seeds x 2 hyperparameter draws
> and a backtest to 2023. The cost-aware extension runs use **20** CPD contexts,
> 10 seeds x 2 draws and a backtest to 2025. See [Caveats](#caveats).

## Setup

Needs Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

On Windows with an NVIDIA GPU, install the CUDA build of PyTorch first
(`pip install torch --index-url https://download.pytorch.org/whl/cu128`), otherwise
training runs on the CPU.

Put your WRDS username in `configs/data.json` (replace `"temp"`). The first download
asks for your password.

`data/` is gitignored, so a fresh clone has to run steps 1 and 2. The result tables and
figures are committed in `results/replication/` and `results/extension/`. The large outputs
(predictions, model weights, live progress files) are not.

## Results

All returns are out of sample, scaled to 15% annual volatility. Expanding windows train from
1990 and test in 5-year blocks. Max drawdown is measured on summed (not compounded) daily
returns, so it can go below -100%.

### Replication (before costs)

**Gross performance, 1995-2023**. X-Trend models use 10 CPD contexts of up to 21 days.

| Model | Loss | Sharpe<br>1995-2023 | Sharpe<br>2018-2023 | Annual<br>return | Max<br>drawdown |
|:---|:---|---:|---:|---:|---:|
| **X-Trend** | Sharpe | **2.13** | **2.21** | **31.9%** | **-26.2%** |
| X-Trend-G | Gaussian NLL + Sharpe | 1.83 | 1.34 | 27.5% | -30.7% |
| Baseline (no context) | Sharpe | 1.79 | 1.01 | 26.9% | -32.6% |
| X-Trend-Q | Quantile + Sharpe | 1.54 | 1.25 | 23.1% | -39.7% |
| TSMOM | - | 1.12 | 0.47 | 16.7% | -31.0% |
| MACD | - | 0.94 | 0.64 | 14.2% | -31.8% |
| Long | - | 0.80 | 0.55 | 12.1% | -49.7% |

Sharpe here is computed over the whole period. Source:
`results/replication/tables/main_results.md`.

**Comparison with the paper.** The paper's Sharpe ratios are averages of yearly Sharpe
ratios, so this table puts ours on that same basis (the mean of the yearly values in
`results/replication/tables/<run>_sharpe_by_year.csv`):

| Model | Ours: avg. yearly Sharpe<br>1995-2023 | Our rank | Paper: avg. yearly Sharpe<br>1995-2023 | Paper rank |
|:---|---:|---:|---:|---:|
| X-Trend | **2.31** | 1 | **3.17** | 1 |
| X-Trend-G | 2.13 | 2 | 3.11 | 2 |
| Baseline (no context) | 2.02 | 3 | 2.91 | 4 |
| X-Trend-Q | 1.86 | 4 | 3.07 | 3 |
| TSMOM | 1.17 | 5 | 1.01 | 5 |
| MACD | 0.94 | 6 | 0.71 | 6 |
| Long | 0.90 | 7 | 0.60 | 7 |

| Headline claim (avg. yearly Sharpe) | Ours | Paper |
|:---|---:|---:|
| X-Trend over Baseline, 1995-2023 | +14% (2.31 vs 2.02) | +9% (3.17 vs 2.91) |
| X-Trend over Baseline, 2018-2023 | +98% (2.40 vs 1.21) | see paper |
| X-Trend over TSMOM, 1995-2023 | 2.0x (2.31 vs 1.17) | 3.1x (3.17 vs 1.01) |
| X-Trend over TSMOM, 2018-2023 | 5.1x (2.40 vs 0.47) | ~10x |

- **What replicates:** the ordering. X-Trend is first, the neural models beat the three trend
  benchmarks, and X-Trend beats the no-context Baseline, by more than in the paper. X-Trend
  also has the best return and the smallest drawdown.
- **What doesn't:** the levels. Our neural models' Sharpe ratios are about 0.8-1.2 lower than
  the paper's, and X-Trend's edge over TSMOM is about half the paper's. We put this down to
  our data (WRDS, not the paper's Pinnacle data) and the much smaller training budget
  (6 models per window vs 100). Also, X-Trend-Q falls below the Baseline here, while in
  the paper it beats it.

### Extension: transaction costs

**Performance at base costs** (1-10 bp one-way by asset class; see
[step 4](#4-extension-transaction-costs)). For the cost-aware models we show the λ with the
best net Sharpe (on the slides) and the λ picked on validation.

| Strategy | Gross<br>Sharpe | Net Sharpe<br>1995-2023 | Net Sharpe<br>2018-2023 | Net Sharpe<br>2024-2025 | Net annual<br>return | Net max<br>drawdown | Turnover<br>(x/yr) | Break-even<br>(uniform bp) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Cost-blind (replication runs, 10 contexts)* | | | | | | | | |
| X-Trend | 2.13 | 0.55 | 0.39 | - | 8.3% | -75.4% | 66.6 | 3.5 |
| X-Trend (smoothed) | 2.06 | 0.65 | 0.70 | - | 9.8% | -66.3% | 57.2 | 3.8 |
| Baseline | 1.79 | 0.60 | -0.19 | - | 8.9% | -58.1% | 72.2 | 3.7 |
| *Cost-aware (20 contexts)* | | | | | | | | |
| **Baseline-TC (λ = 5)** | 1.09 | **1.03** | 0.52 | 0.89 | **15.5%** | -40.6% | 8.0 | 51.3 |
| X-Trend-TC (λ = 3) | 0.98 | 0.93 | 0.48 | 0.76 | 13.9% | -51.1% | 7.3 | 49.5 |
| Baseline-TC (λ on validation) | 1.04 | 0.83 | 0.38 | **1.07** | 12.5% | -35.0% | 25.3 | 12.2 |
| X-Trend-TC (λ on validation) | 0.91 | 0.77 | 0.29 | 0.98 | 11.5% | -62.6% | 16.8 | 16.4 |
| *Benchmarks* | | | | | | | | |
| TSMOM | 1.12 | 1.01 | 0.35 | 0.97 | 15.1% | **-32.0%** | 19.9 | 26.8 |
| MACD | 0.94 | 0.87 | **0.56** | -0.35 | 13.1% | -33.6% | 9.1 | 33.4 |
| Long | 0.80 | 0.78 | 0.53 | 0.85 | 11.7% | -50.1% | 5.7 | 75.1 |

**Cost-aware runs at every λ**, net of base costs, 1995-2023:

| λ | Baseline-TC<br>net Sharpe | Baseline-TC<br>net max DD | X-Trend-TC<br>net Sharpe | X-Trend-TC<br>net max DD |
|:---|---:|---:|---:|---:|
| 1 | 0.87 | -37.9% | 0.85 | -31.7% |
| 2 | 0.91 | -36.7% | 0.92 | -41.8% |
| 3 | 0.97 | -45.0% | **0.93** | -51.1% |
| 5 | **1.03** | -40.6% | 0.91 | -51.9% |
| 10 | 0.97 | -47.4% | 0.87 | -60.6% |
| picked on validation | 0.83 | -35.0% | 0.77 | -62.6% |

Source: `results/extension/tables/net_comparison.md`. It also has the -G / -Q models,
2013-2023, cost drag and break-even multiples.

- **Costs erase the cost-blind models' edge.** The neural models turn over 50-72 times a
  year and break even at only 3-4 bp. Net of costs, cost-blind X-Trend (0.55) falls below
  TSMOM (1.01), and its drawdown deepens from -26% to -75%.
- **Smoothing helps a little** (X-Trend 0.55 -> 0.65). It slows the same signal down but
  doesn't change it.
- **Costs in the loss help more.** Net Sharpe rises to 0.93 for X-Trend-TC and 1.03 for
  Baseline-TC, and turnover falls to 7-8x a year. Even so, X-Trend-TC does not beat TSMOM
  over 1995-2023, and its drawdown (-51%) is deeper than TSMOM's (-32%).
- **Answer to our question:** the paper's model, trained as in the paper, does not keep its
  edge at realistic costs. With costs in the loss it becomes investable, but it only ties
  simple trend rules.

### Training settings

| | Paper | Replication (cost-blind) | Extension (cost-aware) |
|---|---|---|---|
| Context set | 15 configurations | CPD, ≤ 21 days, **10 contexts** | CPD, ≤ 21 days, **20 contexts** |
| Ensemble size per window | 10 | 3 | 10 |
| Hyperparameter draws per member (best kept) | 10 | 2 | 2 |
| Models trained per window | 100 | 6 | 20 |
| Batches per epoch | all | at most 300 | at most 300 |
| Backtest | 1995-2023 | 1995-2023 | 1995-2025 |
| Max epochs / early stopping | 100 / 10 | 100 / 10 | 100 / 10 |
| Optimizer | Adam, lr 0.001 | Adam, lr 0.001 | Adam, lr 0.001 |

Hyperparameters are drawn from dropout {0.3, 0.4, 0.5}, hidden size {64, 128}, batch size
{64, 128} and max gradient norm {0.01, 1, 100}. The draws are seeded by window. The kept
settings for the replication runs are in `results/replication/tables/kept_hyperparameters.csv`.

### Caveats

- **10 vs 20 contexts.** The replication (cost-blind) X-Trend runs use a context set of 10 CPD
  regimes (`*_cpd21_c10`). The cost-aware extension runs use 20 (`*_cpd21_c20_tc<λ>`). The
  cost-blind rows in the extension tables are the replication runs scored net of costs
  (`04_extend.py --blind-ctx cpd21_c10`). So the cost-blind vs cost-aware X-Trend comparison
  changes the loss, the context size and the training budget at the same time.
- **Different budgets.** The replication used 3 seeds x 2 draws per window. The extension
  used 10 seeds x 2 draws. This applies to the Baseline too, even though it has no context
  set.
- **Different backtest end.** The replication runs stop at 2023, so they have no 2024-2025
  numbers. The cost-aware runs and the benchmarks go to 2025.
- **λ chosen with hindsight.** λ = 3 (X-Trend-TC) and λ = 5 (Baseline-TC) are the λ values
  with the best net Sharpe on the test period, as shown on the slides. The "λ on validation"
  rows pick λ per window on the validation slice (`results/extension/tables/lambda_choice.csv`),
  so they are the honest out-of-sample version, and they score lower.
- **Small budget, single run.** We trained 6-20 models per window, against the paper's 100,
  and ran everything once (the paper averages 10 repeats). So close gaps may not survive a
  rerun. GPU training isn't bit-for-bit deterministic, so a rerun gives close but not
  identical numbers.
- **Assumed costs.** Costs are tiers we assumed by asset class (WRDS has no bid-ask data).
  Holding costs, leverage, the risk-free rate and slippage are not modeled.

### Where the results are

`results/replication/`:

- `tables/main_results.md` / `.csv`: the replication table above
- `tables/<run>_metrics.csv`: full metrics for each run vs. the benchmarks
- `tables/<run>_sharpe_by_year.csv`: Sharpe per calendar year
- `tables/<run>_training_log.csv`: every model trained (settings, validation loss, epochs)
- `figures/<run>_returns.png`: cumulative return, rolling Sharpe and drawdown

`results/extension/`: see [step 4](#4-extension-transaction-costs).

Run names:

| Run | Model |
|---|---|
| `baseline_sharpe` | Baseline (replication) |
| `xtrend_sharpe_cpd21_c10` | X-Trend (replication) |
| `xtrend_gauss_cpd21_c10` | X-Trend-G (replication) |
| `xtrend_qre_cpd21_c10` | X-Trend-Q (replication) |
| `baseline_sharpe_tc<λ>` | Baseline-TC, λ ∈ {1, 2, 3, 5, 10} |
| `xtrend_sharpe_cpd21_c20_tc<λ>` | X-Trend-TC, λ ∈ {1, 2, 3, 5, 10} |

The `*_quick` and `xtrend_sharpe_cpd21_c10_tc1` / `_tc2` files are older test runs and are not
part of the final results.

## Reproducing the final results

There is no single command. The replication and the extension were trained with different
`configs/model.json` settings, and the context size and backtest end are not command-line
flags. Run steps 1-2 below first, then these two phases. Training needs a GPU. Add
`--device cuda` or `--device mps` to every `03_replicate.py` command.

**Phase A: replication (10 contexts, backtest to 2023).** In `configs/model.json` set
`context.size` to `10` and `backtest.test_end` to `"2023-12-31"`, then:

```bash
python scripts/03_replicate.py --model baseline --seeds 3 --search-iterations 2 --max-steps-per-epoch 300
python scripts/03_replicate.py --seeds 3 --search-iterations 2 --max-steps-per-epoch 300
python scripts/03_replicate.py --loss gauss --seeds 3 --search-iterations 2 --max-steps-per-epoch 300
python scripts/03_replicate.py --loss qre --seeds 3 --search-iterations 2 --max-steps-per-epoch 300
python scripts/08_results_table.py --max-steps-per-epoch 300   # -> results/replication/tables/main_results.*
```

**Phase B: cost-aware extension (20 contexts, backtest to 2025).** Set `configs/model.json`
back to `context.size` `20` and `backtest.test_end` `"2025-12-31"` (the committed values),
then train the 10 cost-aware runs. On Windows with CUDA this is what `run_all_variants.ps1`
does (~96 GPU-hours in our run, log in `logs/run_all_summary.log`):

```powershell
powershell -ExecutionPolicy Bypass -File .\run_all_variants.ps1
```

On macOS / Linux, the same runs:

```bash
for lam in 1 2 3 5 10; do
  python scripts/03_replicate.py --tc-lambda $lam --seeds 10 --search-iterations 2 --max-steps-per-epoch 300
  python scripts/03_replicate.py --model baseline --tc-lambda $lam --seeds 10 --search-iterations 2 --max-steps-per-epoch 300
done
```

Then score everything net of costs. This only reads saved predictions, so it needs no GPU:

```bash
python scripts/04_extend.py --blind-ctx cpd21_c10   # -> results/extension/
```

Run `08_results_table.py` in phase A only. With the phase B config it looks for `*_c20`
cost-blind runs, which don't exist.

## Running it

Run everything from the repo root. The scripts are numbered in the order you run them.

### 1. Download prices

```bash
python scripts/01_get_data.py
```

Pulls the futures from WRDS (`start_date` to `end_date` in `configs/data.json`, 1988-2025)
and stitches the contracts into back-adjusted series. Writes `data/raw/futures_close.parquet`.
Datastream stopped updating soybean oil (ZL) on 2025-04-25, so it drops out after that date.
NR, SC, SP and LBS end earlier, as in the paper's data.

### 2. Build features, CPD regimes and training arrays

```bash
python scripts/02_build_dataset.py                 # everything, ~3 hours (CPD)
python scripts/02_build_dataset.py --skip-cpd      # reuse saved CPD, rebuild features + arrays
python scripts/02_build_dataset.py --regimes-only  # re-cut saved CPD scores, takes seconds
```

The CPD step fits a GP change-point model on every day for every asset, which is why
it's slow. Run it once, then use `--skip-cpd` or `--regimes-only` when you change other
settings. `cpd.n_jobs` in `configs/data.json` sets how many CPU cores it uses. Writes the
following to `data/processed/`:

- `xtrend_features.parquet` (Volatility Scaled Returns, MACD Features, & Target Returns)
- `cpd_scores.parquet`
- `cpd_regimes.parquet`
- `xtrend_arrays.npz` (Pre-batched vectorized version of xtrend_features)

### 3. Replicate the paper

```bash
python scripts/03_replicate.py --quick                     # a quick few minutes
python scripts/03_replicate.py --model xtrend --loss sharpe  # X-Trend
python scripts/03_replicate.py --model xtrend --loss gauss   # X-Trend-G
python scripts/03_replicate.py --model xtrend --loss qre     # X-Trend-Q
python scripts/03_replicate.py --model baseline              # no context set
```

Trains an ensemble on each expanding window (train from 1990, test 1995-2000,
2000-2005, ..., up to `backtest.test_end` in `configs/model.json`) and trades the test
periods. With `test_end` 2025-12-31, the last 5-year window ends on 2024-12-31 and 2025 is a
1-year window trained on 1990-2024. The defaults in `configs/model.json` are the paper's
budget (ensemble of 10, 10 hyperparameter draws per member, every training sequence each
epoch, up to 100 epochs), which is 100 models per window and needs a GPU.

Use these flags to cut the run down:

- `--windows 3 4 5`
- `--seeds`
- `--search-iterations`
- `--max-epochs`
- `--max-steps-per-epoch`
- `--device cpu|cuda|mps`

`--tc-lambda <λ>` trains the cost-aware version of a model for the transaction-cost
extension. Its Sharpe loss pays λ x the asset's cost on turnover, and the run name gets
`_tc<λ>`. Leaving it out (or `0`) gives the paper's cost-blind loss.

The context set (method, length, size) comes from `configs/model.json` and goes into the
run name (e.g. `cpd21_c20`). A reduced run saves under the same name as the full run of that
variant (only `--quick` adds a suffix), so running the variant again overwrites it.

Output goes to `results/replication/`:

- metrics and Sharpe by year in `tables/`
- positions per test day in `tables/<run>_predictions.parquet`, and per validation day in
  `tables/<run>_val_predictions.parquet` (`04_extend.py` uses these)
- return and drawdown plots in `figures/`
- model weights in `models/`

To watch the search in the Streamlit dashboard while it runs, add `--live` and start
`07` in a second terminal:

```bash
python scripts/03_replicate.py --model xtrend --loss sharpe --live    # terminal 1
streamlit run scripts/07_streamlit_dashboard.py                      # terminal 2
```

While it trains, the Training tab shows train/val loss and val Sharpe for every model in
the search, and Performance fills in as each window finishes. Once the run is done, the
dashboard switches to the final results, and the Training tab shows every model's
validation loss and which ones made the ensemble. On Windows, `--live` can crash a run if
the dashboard is reading a progress file at the moment it is replaced, so leave it off for
long unattended runs.

To run every context variant one after another, use `--all`:

```bash
python scripts/03_replicate.py --all --live --device mps
```

For each loss (Sharpe, Gaussian, quantile) that's the baseline plus X-Trend with every
context type and size: CPD 21/63, final hidden state 21/63 and time-equivalent, each
with 10, 20 and 30 contexts. That makes 48 runs. Runs that already have results get
skipped, so if it stops you can run the same command again and it picks up where it
left off. Only the run that was in progress starts over. When it finishes,
`results/replication/tables/sweep_summary.csv` lists every run's metrics next to the
benchmarks'. The other flags (`--seeds`, `--search-iterations`, `--max-steps-per-epoch`,
...) apply to every run in the sweep. Add `--redo` to rerun finished runs. `--all` covers
the cost-blind variants only. We did not run it: it is more than our compute allows, so we
used the single CPD-21 context set for the reasons below.

- CPD-segmented contexts are the paper's main contribution.
- It's the configuration behind the paper's best X-Trend (Sharpe loss) result.
- 21-day contexts are much cheaper to train than 63-day ones.

### 4. Extension: transaction costs

Do the X-Trend models still beat the Baseline and Long/TSMOM/MACD once every strategy pays
realistic trading costs? This follows our project proposal.

- **Costs.** Each asset pays a one-way cost on turnover sigma_tgt |z_t/sigma_t -
  z_{t-1}/sigma_{t-1}|, so trading comes both from changing views and from volatility
  targeting. The base costs are set by asset class in `configs/model.json` (`costs.tiers`):
  1 bp for equity indices and government bonds, 2 for FX, 3 for energy and metals, 5 for
  agriculture and livestock, and 10 for thin markets. They are assumptions (WRDS has no
  bid-ask data).
- **Cost-aware models** (`03_replicate.py --tc-lambda <λ>`). The Sharpe loss is computed on
  returns net of λ x cost x turnover, following Lim, Zohren & Roberts (2019), and early
  stopping uses the same net loss. Runs: Baseline-TC and X-Trend-TC at λ = 1, 2, 3, 5 and 10.
- **λ on validation.** For each model, the λ whose run has the best net Sharpe at base costs
  on each window's validation slice, so λ is never picked on the test period.
- **Smoothing control.** Each cost-blind model trades the same signal more slowly:
  z^s_t = (1 - kappa) z^s_{t-1} + kappa z_t, with kappa picked per window on the validation
  slice's net Sharpe at base costs.
- **Scoring.** Every model and benchmark pays the same costs. Scenarios: 0.5x, 1x and 2x the
  base costs, uniform 1, 2, 5 and 10 bp, and base costs doubled before 2005. Periods:
  1995-2023, 2013-2023, 2018-2023 and 2024-2025.

```bash
python scripts/04_extend.py --blind-ctx cpd21_c10   # final results: cost-blind runs with 10 contexts
python scripts/04_extend.py                         # cost-blind runs with the context set in model.json
python scripts/04_extend.py --suffix _quick         # on --quick runs, to test the pipeline
```

Runs that haven't finished are skipped. Writes to `results/extension/`:

- `tables/net_comparison.csv` / `.md`: the headline table at base costs (gross and net
  Sharpe, return, drawdown, turnover, cost drag, break-even costs), each X-Trend model next to
  the Baseline in the same form (cost-blind, smoothed, cost-aware at each λ, λ on
  validation). It also shows each model's share of days long and position std. The script
  prints a warning for any model that has collapsed to a fixed position (long or short on
  ~every day, or almost no variation), which makes it the Long benchmark or its mirror.
- `tables/cost_grid.csv`: every strategy x cost scenario x period
- `tables/break_even.csv`: the cost at which net Sharpe falls to 0, overall and by asset class
- `tables/smoothing_kappa.csv`: the kappa picked in each window
- `tables/lambda_choice.csv`: the λ picked on validation in each window
- `figures/sharpe_vs_cost.png`: net Sharpe against a uniform cost, 0-10 bp
- `figures/net_returns.png`: cumulative net returns at base costs
- `figures/lambda_sensitivity.png`: net Sharpe and share of days long against λ

Other extension idea, not implemented: picking the futures by liquidity at the start of
the sample.

### 5. Watch one model train (Preliminary test run for model training)

```bash
python scripts/05_dashboard.py                       # X-Trend, test window 2005-2010
python scripts/05_dashboard.py --loss qre --window 4 --epochs 30
python scripts/05_dashboard.py --no-window           # no GUI, just updates a PNG
```

Opens a matplotlib window showing these while one model trains:

- batch loss
- train/val loss
- validation Sharpe
- test-period performance against the benchmarks

The test period is only for watching and isn't used to pick the model. Closing the
window stops training.

### 6-7. Walk-forward backtest with the Streamlit dashboard

```bash
python scripts/06_backtest_dashboard.py                  # terminal 1
streamlit run scripts/07_streamlit_dashboard.py          # terminal 2
```

`06` trains one setting (no hyperparameter search) on every window and writes its
progress to `results/replication/live/`. Some useful flags:

- `--windows 3 4 5`
- `--model baseline`
- `--seeds 2`
- `--epochs`

Ctrl+C stops it, and finished windows are kept.

`07` reads both the live runs and the finished `03` runs. The sidebar picks the run,
strategies, dates, vol target and transaction cost. It has four tabs:

- Performance
- By period
- Assets
- Training

### 8. Main results table

```bash
python scripts/08_results_table.py --max-steps-per-epoch 300
```

Collects the four cost-blind runs (Baseline, X-Trend, X-Trend-G, X-Trend-Q) for the context
set in `configs/model.json`, plus the benchmarks, into
`results/replication/tables/main_results.md` / `.csv`. It also writes the hyperparameters
each kept model used to `kept_hyperparameters.csv`. Runs that haven't finished are skipped.
`--max-steps-per-epoch` only labels the table (the cap isn't saved in the training logs).

## Running modules directly

The `src/project` modules also run on their own, which is handy for one step:

```bash
python -m project.data                        # same as step 1
python -m project.features                    # features + CPD
python -m project.features --steps regimes    # re-segment saved CPD scores only
python -m project.vectorization_batching      # rebuild arrays, print split sizes
```

## Layout

```
configs/data.json     WRDS login, date range, universe, feature and CPD settings
configs/model.json    sequence lengths, context set, architecture, training, search space, backtest, costs
src/project/
  data.py                    WRDS download and contract stitching
  features.py                returns, MACD, vol scaling, GP change-point detection, regimes
  vectorization_batching.py  flat arrays, expanding windows, batches with context sets
  models.py                  X-Trend, baseline, losses
  training.py                training loop, random search, ensembling, predictions
  evaluation.py              benchmarks, portfolio returns, metrics
  plotting.py                performance plots
scripts/              the numbered steps above (08 builds the main results table)
run_all_variants.ps1  trains the 10 cost-aware runs in a row (Windows + CUDA)
notebooks/            exploration and checks on the data pipeline and arrays
results/replication/  tables/ and figures/ from 03_replicate.py and 08_results_table.py
results/extension/    tables/ and figures/ from 04_extend.py
logs/                 run_all_variants.ps1 timing log
```
