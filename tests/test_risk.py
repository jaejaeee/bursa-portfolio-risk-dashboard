import numpy as np
import pandas as pd
import pytest

from src import risk


@pytest.fixture
def normal_returns():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=2000)
    return pd.Series(rng.normal(0.0005, 0.01, len(idx)), index=idx)


def test_max_drawdown_simple():
    r = pd.Series([0.10, -0.50, 0.20])        # 1 -> 1.1 -> 0.55 -> 0.66
    assert risk.max_drawdown(r) == pytest.approx(-0.5)


def test_annual_return_of_constant_growth():
    r = pd.Series([0.001] * 252)
    assert risk.annual_return(r) == pytest.approx(1.001 ** 252 - 1)


def test_var_methods_agree_on_normal_data(normal_returns):
    h = risk.var_historical(normal_returns, 0.95)
    p = risk.var_parametric(normal_returns, 0.95)
    assert h == pytest.approx(p, rel=0.1)
    assert risk.cvar_historical(normal_returns, 0.95) > h      # ES is always beyond VaR


def test_beta_of_market_with_itself_is_one(normal_returns):
    assert risk.beta(normal_returns, normal_returns) == pytest.approx(1.0)


def test_backtest_breach_rate_close_to_expected(normal_returns):
    bt = risk.backtest_var(normal_returns, window=250, confidence=0.95)
    assert abs(bt["breach_rate"] - 0.05) < 0.02
    assert bt["model_ok_at_5pct"]


def test_random_portfolio_weights_sum_to_one(normal_returns):
    df = pd.DataFrame({"a": normal_returns, "b": normal_returns.shift(1).fillna(0)})
    fr = risk.random_portfolios(df, n=100)
    assert np.allclose(fr[["a", "b"]].sum(axis=1), 1.0)
    assert (fr[["a", "b"]] >= 0).all().all()
