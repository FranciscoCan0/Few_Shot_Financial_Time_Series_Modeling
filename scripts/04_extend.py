"""Step 4: transaction-cost extension (project proposal, Sections 2-7).

Do the X-Trend models still beat the context-free Baseline and Long/TSMOM/MACD once every
strategy pays realistic trading costs? Every strategy is scored net of the same costs:
  - cost-blind runs:  Baseline, X-Trend, X-Trend-G, X-Trend-Q (03_replicate.py)
  - cost-aware runs:  Baseline-TC and X-Trend-TC at each lambda in LAMBDAS (03_replicate.py
                      --tc-lambda 1 / 2 / 3 / 5 / 10), trained on the Sharpe loss net of
                      costs (Eq. 4)
  - lambda on val:    per model, the cost-aware run whose lambda gives the best net Sharpe
                      at base costs on each window's validation slice (like kappa below),
                      so lambda is never picked on the test period
  - smoothing control: each cost-blind model traded more slowly,
                      z^s_t = (1 - kappa) z^s_{t-1} + kappa z_t, with kappa picked per
                      window on the validation slice's net Sharpe at base costs
  - benchmarks:       Long, TSMOM, MACD
Costs: one-way c_i per asset from costs.tiers in model.json (proposal Table 1), paid on
turnover sigma_tgt |z_t / sigma_t - z_{t-1} / sigma_{t-1}| (Eq. 3, 5).

    python scripts/04_extend.py                  # after the runs above have finished
    python scripts/04_extend.py --suffix _quick  # on the --quick runs (a test)
    python scripts/04_extend.py --blind-ctx cpd21_c10   # cost-blind X-Trend runs from the
                                                        # 10-context runs (default: model.json)

Runs that have not finished are skipped. Writes to results/extension/:
  tables/net_comparison.csv / .md  base costs, 1995-2023: gross and net Sharpe, return,
                                   drawdown, turnover, share of days long and position
                                   std (to spot a model collapsed to a fixed position),
                                   cost drag, break-even costs; net Sharpe also for
                                   2013-2023, 2018-2023 and 2024-2025
  tables/cost_grid.csv             every strategy x cost scenario x period (1995-2023,
                                   2013-2023, 2018-2023, 2024-2025)
  tables/break_even.csv            break-even cost multiplier, overall and by asset class
  tables/smoothing_kappa.csv       the kappa picked in each window
  tables/lambda_choice.csv         the lambda picked on validation in each window
  figures/sharpe_vs_cost.png       net Sharpe against a uniform cost, 0-10 bp
  figures/net_returns.png          cumulative net returns at base costs
  figures/lambda_sensitivity.png   net Sharpe and share of days long against lambda
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project import evaluation as E
from project import features
from project import plotting as P
from project import vectorization_batching as V
from project.data import ROOT

TABLES_IN = ROOT / "results" / "replication" / "tables"
OUT = ROOT / "results" / "extension"

def _context_tag():
    """The context part of the run names, as 03_replicate.run_name builds it from
    configs/model.json (e.g. cpd21_c20)."""
    c = json.loads((ROOT / "configs" / "model.json").read_text())["context"]
    length = "" if c["method"] == "time_equivalent" else c["length"]
    return f"{c['method']}{length}_c{c['size']}"


CTX = _context_tag()
LAMBDAS = [1, 2, 3, 5, 10]       # cost-aware runs looked for (03_replicate.py --tc-lambda)
VAL_FORM = "TC λ on val"


def runs(blind_ctx=CTX):
    """(run name, label, model, form, lambda) for every run 04 looks for. The cost-blind
    X-Trend runs can come from another context set (blind_ctx) than the cost-aware ones."""
    out = [("baseline_sharpe", "Baseline", "Baseline", "cost-blind", None),
           (f"xtrend_sharpe_{blind_ctx}", "X-Trend", "X-Trend", "cost-blind", None),
           (f"xtrend_gauss_{blind_ctx}", "X-Trend-G", "X-Trend-G", "cost-blind", None),
           (f"xtrend_qre_{blind_ctx}", "X-Trend-Q", "X-Trend-Q", "cost-blind", None)]
    for model, prefix in [("Baseline", "baseline_sharpe"), ("X-Trend", f"xtrend_sharpe_{CTX}")]:
        out += [(f"{prefix}_tc{lam:g}", f"{model}-TC (λ={lam:g})", model, f"TC λ={lam:g}", lam)
                for lam in LAMBDAS]
    return out


BENCHMARKS = [("long", "Long"), ("tsmom", "TSMOM"), ("macd", "MACD")]
PERIODS = {"1995-2023": ("1995-01-01", "2023-12-31"), "2013-2023": ("2013-01-01", "2023-12-31"),
           "2018-2023": ("2018-01-01", "2023-12-31"), "2024-2025": ("2024-01-01", "2025-12-31")}
MAIN = PERIODS["1995-2023"]      # the period the headline columns and break-evens use
KAPPAS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
UNIFORM_BP = [1, 2, 5, 10]
# fixed categorical order (one colour per model in every panel); benchmarks in grays
COLORS = {"Baseline": "#2a78d6", "X-Trend": "#eb6834", "X-Trend-G": "#1baf7a",
          "X-Trend-Q": "#eda100", "Long": "#555555", "TSMOM": "#888888", "MACD": "#aaaaaa"}


def smooth(pos, kappa_by_window):
    """z^s_t = (1 - kappa) z^s_{t-1} + kappa z_t per ticker, continuing across windows, with
    each day's kappa from its window (test_start); the first day starts at z."""
    p = pos.sort_values(["ticker", "date"]).copy()
    k = p["test_start"].map(kappa_by_window).to_numpy()
    z, tick, out = p["position"].to_numpy(), p["ticker"].to_numpy(), np.empty(len(p))
    for i in range(len(p)):
        new = i == 0 or tick[i] != tick[i - 1]
        out[i] = z[i] if new else (1 - k[i]) * out[i - 1] + k[i] * z[i]
    p["position"] = out
    return p


def pick_kappa(val, cost):
    """Per window, the kappa with the best net Sharpe on the validation predictions."""
    best = {}
    for window, v in val.groupby("test_start"):
        sharpe = {k: E.metrics(E.portfolio_returns(smooth(v, {window: k}), cost=cost))["sharpe"]
                  for k in KAPPAS}
        best[window] = max(sharpe, key=sharpe.get)
    return best


def pick_lambda(val_by_lambda, cost):
    """Per window, the lambda whose validation predictions give the best net Sharpe at
    `cost` (the base costs: what trading actually pays, whatever lambda was trained with)."""
    windows = set.intersection(*(set(v["test_start"]) for v in val_by_lambda.values()))
    best = {}
    for window in sorted(windows):
        sharpe = {lam: E.metrics(E.portfolio_returns(v[v["test_start"] == window],
                                                     cost=cost))["sharpe"]
                  for lam, v in val_by_lambda.items()}
        best[window] = max(sharpe, key=lambda k: -np.inf if pd.isna(sharpe[k]) else sharpe[k])
    return best


def to_markdown(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--suffix", default="", help="run name suffix, e.g. _quick")
    p.add_argument("--blind-ctx", default=CTX,
                   help=f"context tag of the cost-blind X-Trend runs (default {CTX}, from "
                        "model.json); e.g. cpd21_c10 to use the 10-context runs")
    args = p.parse_args()

    cfg = features.load_config()
    mcfg = V.load_model_config(data_cfg=cfg)
    arrays = V.load_arrays(cfg, mcfg)
    vol = mcfg["backtest"]["vol_target"]
    base = E.asset_costs(mcfg)
    tiers = E.asset_tiers(mcfg)
    pre_mult = mcfg["costs"]["pre_2005_multiplier"]
    for d in ["tables", "figures"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)

    # every strategy as (label, model, form, positions, column)
    strategies, kappas, tc = [], [], {}       # tc: model -> {lambda: (test, val)}
    for run, label, model, form, lam in runs(args.blind_ctx):
        path = TABLES_IN / f"{run}{args.suffix}_predictions.parquet"
        if not path.exists():
            print(f"skipping {label}: {path.relative_to(ROOT)} not found (run not finished)")
            continue
        pred = pd.read_parquet(path)
        strategies.append((label, model, form, pred, "position"))
        val_path = TABLES_IN / f"{run}{args.suffix}_val_predictions.parquet"
        if lam is not None and val_path.exists():
            tc.setdefault(model, {})[lam] = (pred, pd.read_parquet(val_path))
        if form == "cost-blind":
            if not val_path.exists():
                print(f"no smoothing control for {label}: {val_path.name} not found")
                continue
            k = pick_kappa(pd.read_parquet(val_path), base)
            kappas += [{"model": label, "test_start": w, "kappa": v} for w, v in k.items()]
            strategies.append((f"{label} (smoothed)", model, "smoothed", smooth(pred, k),
                               "position"))
    # lambda chosen on validation: per window, the test positions of the best lambda there
    lam_rows = []
    for model, by_lam in tc.items():
        if len(by_lam) < 2:
            continue
        choice = pick_lambda({lam: v for lam, (_, v) in by_lam.items()}, base)
        pos = pd.concat([by_lam[lam][0][by_lam[lam][0]["test_start"] == w]
                         for w, lam in choice.items()], ignore_index=True)
        strategies.append((f"{model}-TC (λ on val)", model, VAL_FORM, pos, "position"))
        lam_rows += [{"model": model, "test_start": w, "lambda": lam,
                      "lambdas_tried": " ".join(f"{x:g}" for x in sorted(by_lam))}
                     for w, lam in choice.items()]
    if not strategies:
        raise SystemExit("no finished runs found: run 03_replicate.py first")
    # benchmarks on every row any run trades (runs may cover different test periods)
    rows_all = np.unique(np.concatenate([s[3]["row"].to_numpy() for s in strategies]))
    bench = E.benchmark_positions(arrays, rows_all)
    strategies += [(label, label, "benchmark", bench, col) for col, label in BENCHMARKS]

    # daily gross return and daily costs per unit of each cost scale; net = gross - k * cost
    daily = {}
    for label, _, _, pos, col in strategies:
        daily[label] = {"gross": E.portfolio_returns(pos, col, 0.0, vol),
                        "uniform": E.daily_costs(pos, col, 1.0, vol),        # = turnover
                        "tiers": E.daily_costs(pos, col, base, vol),
                        "tiers_pre": E.daily_costs(pos, col, base, vol, pre_mult)}
    scenarios = {"gross": ("tiers", 0.0), "tiers 0.5x": ("tiers", 0.5),
                 "tiers 1x": ("tiers", 1.0), "tiers 2x": ("tiers", 2.0),
                 f"tiers 1x, pre-2005 x{pre_mult:g}": ("tiers_pre", 1.0),
                 **{f"uniform {bp} bp": ("uniform", bp / 1e4) for bp in UNIFORM_BP}}

    rows = []
    for label, model, form, _, _ in strategies:
        d = daily[label]
        for scen, (kind, k) in scenarios.items():
            cost = d[kind].reindex(d["gross"].index, fill_value=0) * k
            net = d["gross"] - cost
            table = E.compare({label: net}, PERIODS, vol)
            for (_, period), m in table.iterrows():
                if period == "all":
                    continue
                a, b = PERIODS[period]
                g, c = d["gross"].loc[a:b], cost.loc[a:b]
                rows.append({"strategy": label, "model": model, "form": form,
                             "scenario": scen, "period": period, **m,
                             "turnover": d["uniform"].loc[a:b].mean() * 252,
                             "cost_drag": E.cost_drag(g, c, vol)})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "tables" / "cost_grid.csv", index=False)

    # headline: base costs, whole sample, with break-even costs
    ts = {k: s.loc[MAIN[0]:MAIN[1]] for k, s in daily["TSMOM"].items()}
    head = []
    for label, model, form, pos, col in strategies:
        d = {k: s.loc[MAIN[0]:MAIN[1]] for k, s in daily[label].items()}
        z = pos[col]
        g = grid[(grid.strategy == label) & (grid.period == "1995-2023")].set_index("scenario")
        net = grid[(grid.strategy == label) & (grid.scenario == "tiers 1x")].set_index("period")
        head.append({
            "Strategy": label, "Form": form,
            "Gross Sharpe": round(g.loc["gross", "sharpe"], 2),
            "Net Sharpe": round(g.loc["tiers 1x", "sharpe"], 2),
            **{f"Net Sharpe {p}": round(net.loc[p, "sharpe"], 2) for p in PERIODS
               if p != "1995-2023"},
            "Net annual return": f"{g.loc['tiers 1x', 'annual_return']:.1%}",
            "Max drawdown": f"{g.loc['tiers 1x', 'max_drawdown']:.1%}",
            "Turnover (x/yr)": round(g.loc["tiers 1x", "turnover"], 1),
            "Share long": round((z > 0).mean(), 2),
            "Position std": round(float(z.std()), 2),
            "Cost drag": f"{g.loc['tiers 1x', 'cost_drag']:.2%}",
            "Break-even (x base costs)": round(E.break_even(d["gross"], d["tiers"]), 1),
            "Break-even (uniform bp)": round(E.break_even(d["gross"], d["uniform"]) * 1e4, 1),
            "Break-even vs TSMOM (x base)": (np.nan if label == "TSMOM" else round(
                E.break_even(d["gross"], d["tiers"], ts["gross"], ts["tiers"]), 2)),
        })
    head = pd.DataFrame(head)
    for _, r in head[head["Form"] != "benchmark"].iterrows():
        if r["Share long"] >= 0.99 or r["Share long"] <= 0.01 or r["Position std"] < 0.05:
            print(f"WARNING: {r['Strategy']} looks collapsed to a fixed position "
                  f"(share long {r['Share long']}, position std {r['Position std']})")
    head.to_csv(OUT / "tables" / "net_comparison.csv", index=False)
    note = (f"\n\nBase costs: one-way bp by asset class (configs/model.json costs.tiers). "
            f"Returns scaled to {vol:.0%} volatility. Break-even: the multiple of the base "
            f"costs (or the uniform cost) at which net Sharpe falls to 0, or to TSMOM's paying "
            f"the same costs (0 = already below at zero cost). Share long / position std: a model "
            f"that is long (or short) on ~every day with little variation has collapsed to a "
            f"fixed position, i.e. it is the Long benchmark (or its mirror).\n")
    (OUT / "tables" / "net_comparison.md").write_text(to_markdown(head) + note, encoding="utf-8")
    if kappas:
        pd.DataFrame(kappas).to_csv(OUT / "tables" / "smoothing_kappa.csv", index=False)
    if lam_rows:
        pd.DataFrame(lam_rows).to_csv(OUT / "tables" / "lambda_choice.csv", index=False)

    # break-even by asset class (each class as its own equal-weighted portfolio)
    be = []
    for label, _, form, pos, col in strategies:
        for tier in ["all", *tiers.unique()]:
            sub = pos if tier == "all" else pos[pos["ticker"].isin(tiers.index[tiers == tier])]
            sub = sub[sub["next_date"] <= pd.Timestamp(MAIN[1])]
            g = E.portfolio_returns(sub, col, 0.0, vol)
            be.append({"strategy": label, "form": form, "asset_class": tier,
                       "gross_sharpe": E.metrics(g)["sharpe"],
                       "break_even_x_base": E.break_even(g, E.daily_costs(sub, col, base, vol)),
                       "break_even_uniform_bp":
                           E.break_even(g, E.daily_costs(sub, col, 1.0, vol)) * 1e4})
    pd.DataFrame(be).to_csv(OUT / "tables" / "break_even.csv", index=False)

    # figure 1: net Sharpe vs a uniform cost, one panel per form, benchmarks in each
    bps = np.linspace(0, 10, 41)

    def curve(label):
        d = {k: s.loc[MAIN[0]:MAIN[1]] for k, s in daily[label].items()}
        u = d["uniform"].reindex(d["gross"].index, fill_value=0)
        return [E.metrics(d["gross"] - bp / 1e4 * u)["sharpe"] for bp in bps]

    forms = [f for f in ["cost-blind", *[f"TC λ={lam:g}" for lam in LAMBDAS], VAL_FORM,
                         "smoothed"]
             if any(s[2] == f for s in strategies)]
    ncols = min(4, len(forms))
    nrows = -(-len(forms) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 4 * nrows), sharey=True,
                             squeeze=False)
    bench_style = {"Long": ":", "TSMOM": "--", "MACD": "-."}
    for ax in axes.flat[len(forms):]:
        ax.set_visible(False)
    for ax, form in zip(axes.flat, forms):
        for label, model, f, _, _ in strategies:
            if f == form:
                ax.plot(bps, curve(label), color=COLORS[model], lw=2, label=label)
        for _, label in BENCHMARKS:
            ax.plot(bps, curve(label), color=COLORS[label], lw=1.2, ls=bench_style[label],
                    label=label)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(form)
        ax.set_xlabel("one-way cost, every asset (bp)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    for row in axes:
        row[0].set_ylabel("net Sharpe 1995-2023")
    fig.suptitle("Net Sharpe ratio against trading cost")
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "sharpe_vs_cost.png", dpi=120)
    plt.close(fig)

    # figure 2: cumulative net returns at base costs (cost-blind models and benchmarks)
    keep = [s[0] for s in strategies if s[2] in ("cost-blind", "benchmark")]
    net = {lab: daily[lab]["gross"] - daily[lab]["tiers"].reindex(daily[lab]["gross"].index,
                                                                    fill_value=0)
           for lab in keep}
    fig = P.plot_performance(net, title="Net of base costs",
                             path=OUT / "figures" / "net_returns.png")
    plt.close(fig)

    # figure 3: net Sharpe (base costs, 1995-2023) and share of days long against lambda
    by = head.set_index("Strategy")
    lam_models = [m for m in ["X-Trend", "Baseline"]
                  if any(f"{m}-TC (λ={lam:g})" in by.index for lam in LAMBDAS)]
    if lam_models:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
        for m in lam_models:
            lams = [lam for lam in LAMBDAS if f"{m}-TC (λ={lam:g})" in by.index]
            rows_m = by.loc[[f"{m}-TC (λ={lam:g})" for lam in lams]]
            a1.plot(lams, rows_m["Net Sharpe"], "o-", color=COLORS[m], lw=2, label=f"{m}-TC")
            a2.plot(lams, rows_m["Share long"], "o-", color=COLORS[m], lw=2, label=f"{m}-TC")
            if f"{m}-TC (λ on val)" in by.index:
                a1.axhline(by.loc[f"{m}-TC (λ on val)", "Net Sharpe"], color=COLORS[m], lw=1,
                           ls="--", label=f"{m}-TC, λ on val")
            if m in by.index:
                a1.axhline(by.loc[m, "Net Sharpe"], color=COLORS[m], lw=1, ls=":",
                           label=f"{m} (cost-blind)")
        for b in ["Long", "TSMOM"]:
            a1.axhline(by.loc[b, "Net Sharpe"], color=COLORS[b], lw=1.2,
                       ls=bench_style[b], label=b)
        a2.axhline(1.0, color=COLORS["Long"], lw=1.2, ls=":", label="Long (always long)")
        for ax, yl in [(a1, "net Sharpe 1995-2023 (base costs)"), (a2, "share of days long")]:
            ax.set_xscale("log")
            ax.set_xticks(LAMBDAS)
            ax.set_xticklabels([f"{lam:g}" for lam in LAMBDAS])
            ax.set_xlabel("λ (weight of the cost penalty in training)")
            ax.set_ylabel(yl)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.suptitle("Cost-aware training: effect of λ")
        fig.tight_layout()
        fig.savefig(OUT / "figures" / "lambda_sensitivity.png", dpi=120)
        plt.close(fig)

    print(head.to_string(index=False))
    print(f"\nsaved {OUT.relative_to(ROOT)}/tables and figures")


if __name__ == "__main__":
    main()
