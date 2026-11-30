# Bursa Malaysia Portfolio Risk Dashboard

Measures the performance and market risk of a portfolio of 10 FBM KLCI blue-chip stocks. Covers returns,
volatility, Sharpe ratio, drawdown, beta, **Value-at-Risk (historical, parametric, Monte Carlo)**,
**Expected Shortfall** and a **Kupiec VaR backtest**, plus an **efficient frontier**. An interactive
**Streamlit** dashboard lets anyone build their own portfolio.

**Stack:** Python, pandas, NumPy, SciPy, yfinance, Plotly, Streamlit, Matplotlib, pytest

## Results (equal-weighted portfolio)

Period: 2021-11-30 to 2026-11-30 (daily data)

| Metric | Equal-weight portfolio | FBM KLCI |
|---|---|---|
| Annual return | 4.8% | 1.3% |
| Annual volatility | 11.4% | 10.5% |
| Sharpe ratio (rf 3%) | 0.15 | -0.17 |
| Max drawdown | -19.2% | -16.6% |
| Beta | 0.95 | 1.00 |
| 1-day VaR 95% (historical / normal / Monte Carlo) | 1.06% / 1.16% / 1.16% | 0.99% |
| 1-day Expected Shortfall 95% | 1.47% | 1.43% |

**VaR backtest:** 52 breaches in 973 days = **5.34%** (expected 5%).
Kupiec p-value 0.63, so the model is **accepted** at the 5% level.

**Max-Sharpe portfolio** (out of 5,000 random portfolios): Sharpe 0.77, return 11.9%, volatility 11.5%.
This is an in-sample result and does not predict future returns.

| Growth of RM1 vs KLCI | VaR backtest |
|---|---|
| ![](reports/figures/cumulative_returns.png) | ![](reports/figures/var_backtest.png) |

| Efficient frontier | Correlation |
|---|---|
| ![](reports/figures/efficient_frontier.png) | ![](reports/figures/correlation.png) |

## What the project does

- [`src/data.py`](src/data.py) downloads 5 years of dividend- and split-adjusted daily prices for Maybank,
  Public Bank, CIMB, Tenaga, Axiata, Petronas Chemicals, IOI, Maxis, IHH and Nestle Malaysia, plus the KLCI.
  Prices are cached to `data/prices.csv` so the project also runs offline.
- [`src/risk.py`](src/risk.py) holds the risk maths as small pure functions:
  - Annualised return (CAGR), volatility (×√252), Sharpe ratio (risk-free rate 3%, close to Malaysia's OPR), max drawdown, beta.
  - VaR three ways: the historical percentile, the normal (parametric) formula, and a Monte Carlo simulation from the covariance matrix.
  - Expected Shortfall (CVaR).
  - A rolling 250-day VaR backtest with no look-ahead, plus Kupiec's proportion-of-failures test.
  - An efficient frontier built from 5,000 random long-only portfolios (Dirichlet weights).
- [`src/report.py`](src/report.py) writes `reports/metrics.json`, per-stock metrics and the charts.
- [`app.py`](app.py) is the Streamlit dashboard. You choose stocks and weights, the VaR confidence level, the risk-free rate and the portfolio size in RM.
- [`tests/test_risk.py`](tests/test_risk.py) checks the maths on cases with known answers.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.data --refresh   # download latest prices (optional, cached data included)
python -m src.report           # reports/metrics.json + figures
python -m pytest -q            # tests
streamlit run app.py           # dashboard at http://localhost:8501
```

## Limitations and next steps

- Historical VaR reacts slowly to sudden volatility, so breaches cluster. EWMA or GARCH volatility would help.
- The efficient frontier uses past mean returns, which are noisy estimates. Constraints or shrinkage would make it more robust.
- Next steps: stress tests (for example the March 2020 crash), and deployment to Streamlit Community Cloud.

*For education only. Not investment advice. Data from Yahoo Finance.*
