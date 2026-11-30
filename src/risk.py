"""Portfolio risk and performance metrics. Pure functions on pandas data, easy to test.

Conventions: `prices` is a DataFrame (dates x tickers) of adjusted close prices,
`returns` are simple daily returns, 252 trading days per year.
VaR is reported as a positive number = the loss you should not exceed with the given confidence.
"""
import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="all")


def portfolio_returns(returns: pd.DataFrame, weights) -> pd.Series:
    w = np.asarray(weights, dtype=float)
    return returns.fillna(0).dot(w / w.sum())


def annual_return(r: pd.Series) -> float:
    """Compound annual growth rate implied by the daily returns."""
    growth = (1 + r).prod()
    return float(growth ** (TRADING_DAYS / len(r)) - 1)


def annual_volatility(r: pd.Series) -> float:
    return float(r.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(r: pd.Series, risk_free: float = 0.03) -> float:
    """Excess return per unit of risk. risk_free is annual (approx. Malaysian OPR)."""
    vol = annual_volatility(r)
    return float((annual_return(r) - risk_free) / vol) if vol else float("nan")


def max_drawdown(r: pd.Series) -> float:
    """Largest peak-to-trough fall of the cumulative value (negative number)."""
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def beta(r: pd.Series, market: pd.Series) -> float:
    """Sensitivity to the market index: 1.2 means the portfolio moves 1.2% when the market moves 1%."""
    both = pd.concat([r, market], axis=1).dropna()
    cov = np.cov(both.iloc[:, 0], both.iloc[:, 1])
    return float(cov[0, 1] / cov[1, 1])


# ---------------- Value at Risk ----------------
def var_historical(r: pd.Series, confidence: float = 0.95) -> float:
    """Loss threshold from the empirical distribution of past returns."""
    return float(-np.percentile(r.dropna(), 100 * (1 - confidence)))


def var_parametric(r: pd.Series, confidence: float = 0.95) -> float:
    """Assumes returns are normally distributed: VaR = -(mean + z * std)."""
    z = stats.norm.ppf(1 - confidence)
    return float(-(r.mean() + z * r.std()))


def var_monte_carlo(returns: pd.DataFrame, weights, confidence: float = 0.95,
                    n_sims: int = 50_000, seed: int = 42) -> float:
    """Simulate correlated daily returns from a multivariate normal fitted to history."""
    rng = np.random.default_rng(seed)
    clean = returns.dropna()
    sims = rng.multivariate_normal(clean.mean().to_numpy(), clean.cov().to_numpy(), size=n_sims)
    w = np.asarray(weights, dtype=float)
    port = sims @ (w / w.sum())
    return float(-np.percentile(port, 100 * (1 - confidence)))


def cvar_historical(r: pd.Series, confidence: float = 0.95) -> float:
    """Expected Shortfall: the average loss on the days that are worse than VaR."""
    var = var_historical(r, confidence)
    tail = r[r <= -var]
    return float(-tail.mean())


def backtest_var(r: pd.Series, window: int = 250, confidence: float = 0.95) -> dict:
    """Rolling historical VaR backtest with Kupiec's proportion-of-failures test.

    Each day, VaR is estimated from the previous `window` days only, then compared with the
    actual return. A good model is breached on about (1 - confidence) of days.
    """
    r = r.dropna()
    var_series = -r.rolling(window).quantile(1 - confidence).shift(1)
    test = pd.concat([r, var_series], axis=1, keys=["ret", "var"]).dropna()
    breaches = test["ret"] < -test["var"]
    n, x = len(test), int(breaches.sum())
    p = 1 - confidence
    rate = x / n
    # Kupiec likelihood-ratio test (chi-squared with 1 degree of freedom)
    if 0 < x < n:
        lr = -2 * ((n - x) * np.log(1 - p) + x * np.log(p)
                   - (n - x) * np.log(1 - rate) - x * np.log(rate))
    else:
        lr = float("inf")
    p_value = float(1 - stats.chi2.cdf(lr, df=1))
    return {"days": n, "breaches": x, "breach_rate": rate, "expected_rate": p,
            "kupiec_p_value": p_value, "model_ok_at_5pct": p_value > 0.05,
            "series": test.assign(breach=breaches)}


# ---------------- Efficient frontier ----------------
def random_portfolios(returns: pd.DataFrame, n: int = 5000, risk_free: float = 0.03,
                      seed: int = 42) -> pd.DataFrame:
    """Simulate random long-only weightings and record their annual return, volatility and Sharpe."""
    rng = np.random.default_rng(seed)
    mu = returns.mean().to_numpy() * TRADING_DAYS
    cov = returns.cov().to_numpy() * TRADING_DAYS
    w = rng.dirichlet(np.ones(len(mu)), size=n)          # rows sum to 1, all >= 0
    ret = w @ mu
    vol = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    out = pd.DataFrame(w, columns=returns.columns)
    out["return"], out["volatility"] = ret, vol
    out["sharpe"] = (ret - risk_free) / vol
    return out


def summary(r: pd.Series, market: pd.Series | None = None, risk_free: float = 0.03) -> dict:
    out = {
        "annual_return": annual_return(r),
        "annual_volatility": annual_volatility(r),
        "sharpe": sharpe_ratio(r, risk_free),
        "max_drawdown": max_drawdown(r),
        "var_95_hist": var_historical(r, 0.95),
        "var_99_hist": var_historical(r, 0.99),
        "var_95_param": var_parametric(r, 0.95),
        "cvar_95": cvar_historical(r, 0.95),
    }
    if market is not None:
        out["beta"] = beta(r, market)
    return out
