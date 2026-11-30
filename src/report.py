"""Produce a static risk report for an equal-weighted portfolio of the 10 stocks.

Outputs reports/metrics.json and charts in reports/figures/.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import risk
from src.data import BENCHMARK, ROOT, STOCKS, load_prices

FIG = ROOT / "reports" / "figures"
N_PORTFOLIOS = 5000


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    prices = load_prices()
    rets = risk.daily_returns(prices)
    stocks, market = rets[list(STOCKS)], rets[BENCHMARK]
    weights = np.ones(len(STOCKS)) / len(STOCKS)
    port = risk.portfolio_returns(stocks, weights)

    s = risk.summary(port, market)
    s["var_95_monte_carlo"] = risk.var_monte_carlo(stocks, weights, 0.95)
    bt = risk.backtest_var(port, window=250, confidence=0.95)
    frontier = risk.random_portfolios(stocks, n=N_PORTFOLIOS)
    best = frontier.loc[frontier["sharpe"].idxmax()]
    minvar = frontier.loc[frontier["volatility"].idxmin()]

    per_stock = pd.DataFrame({STOCKS[t]: risk.summary(stocks[t], market) for t in STOCKS}).T

    metrics = {
        "period": f"{prices.index.min().date()} to {prices.index.max().date()}",
        "n_stocks": len(STOCKS),
        "years": round(len(prices) / 252, 1),
        "equal_weight_portfolio": {k: round(v, 4) for k, v in s.items()},
        "klci_index": {k: round(v, 4) for k, v in risk.summary(market).items()},
        "var_backtest": {k: (round(v, 4) if isinstance(v, float) else v)
                         for k, v in bt.items() if k != "series"},
        "max_sharpe_portfolio": {STOCKS.get(k, k): round(float(v), 4) for k, v in best.items()},
        "min_variance_portfolio": {STOCKS.get(k, k): round(float(v), 4) for k, v in minvar.items()},
        "n_simulated_portfolios": N_PORTFOLIOS,
    }
    (ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    per_stock.round(4).to_csv(ROOT / "reports" / "per_stock_metrics.csv")

    # Cumulative performance vs index
    plt.figure(figsize=(8, 4.5))
    (1 + port).cumprod().plot(label="Equal-weight portfolio")
    (1 + market).cumprod().plot(label="FBM KLCI")
    plt.title("Growth of RM1"); plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "cumulative_returns.png", dpi=150); plt.close()

    # Drawdown
    wealth = (1 + port).cumprod()
    plt.figure(figsize=(8, 3.5))
    (wealth / wealth.cummax() - 1).plot(color="firebrick")
    plt.title("Portfolio drawdown"); plt.tight_layout(); plt.savefig(FIG / "drawdown.png", dpi=150); plt.close()

    # VaR backtest
    ser = bt["series"]
    plt.figure(figsize=(8, 4))
    plt.plot(ser.index, ser["ret"], lw=0.6, label="daily return")
    plt.plot(ser.index, -ser["var"], color="orange", label="-VaR 95%")
    plt.scatter(ser.index[ser["breach"]], ser["ret"][ser["breach"]], color="red", s=8, label="breach")
    plt.title(f"VaR backtest: {bt['breaches']} breaches in {bt['days']} days ({bt['breach_rate']:.1%})")
    plt.legend(); plt.tight_layout(); plt.savefig(FIG / "var_backtest.png", dpi=150); plt.close()

    # Efficient frontier
    plt.figure(figsize=(7, 5))
    sc = plt.scatter(frontier["volatility"], frontier["return"], c=frontier["sharpe"], s=4, cmap="viridis")
    plt.colorbar(sc, label="Sharpe ratio")
    plt.scatter(best["volatility"], best["return"], color="red", marker="*", s=200, label="Max Sharpe")
    plt.scatter(minvar["volatility"], minvar["return"], color="blue", marker="*", s=200, label="Min variance")
    plt.xlabel("Annual volatility"); plt.ylabel("Annual expected return")
    plt.title("Efficient frontier (random portfolios)"); plt.legend(); plt.tight_layout()
    plt.savefig(FIG / "efficient_frontier.png", dpi=150); plt.close()

    # Correlation heatmap
    corr = stocks.rename(columns=STOCKS).corr()
    plt.figure(figsize=(7, 6))
    plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1); plt.colorbar()
    plt.xticks(range(len(corr)), corr.columns, rotation=60, ha="right"); plt.yticks(range(len(corr)), corr.columns)
    plt.title("Correlation of daily returns"); plt.tight_layout()
    plt.savefig(FIG / "correlation.png", dpi=150); plt.close()

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
