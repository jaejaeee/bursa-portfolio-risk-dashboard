"""Interactive dashboard. Run with:  streamlit run app.py"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src import risk
from src.data import BENCHMARK, STOCKS, load_prices

st.set_page_config(page_title="Bursa Malaysia Portfolio Risk", layout="wide")
st.title("Bursa Malaysia Portfolio Risk Dashboard")
st.caption("Daily prices from Yahoo Finance. For education only, not investment advice.")


@st.cache_data
def get_prices():
    return load_prices()


prices = get_prices()
rets = risk.daily_returns(prices)

# ---------- Sidebar: build the portfolio ----------
st.sidebar.header("Portfolio")
chosen = st.sidebar.multiselect("Stocks", list(STOCKS), default=list(STOCKS)[:5], format_func=STOCKS.get)
if not chosen:
    st.warning("Pick at least one stock.")
    st.stop()
st.sidebar.write("Weights (normalised to 100%)")
raw_w = [st.sidebar.slider(STOCKS[t], 0, 100, 20, key=t) for t in chosen]
if sum(raw_w) == 0:
    st.warning("Weights cannot all be zero.")
    st.stop()
weights = np.array(raw_w) / sum(raw_w)
confidence = st.sidebar.select_slider("VaR confidence", [0.90, 0.95, 0.99], value=0.95)
risk_free = st.sidebar.number_input("Risk-free rate (annual)", 0.0, 0.10, 0.03, 0.0025, format="%.4f")
capital = st.sidebar.number_input("Portfolio value (RM)", 1_000, 100_000_000, 100_000, 1_000)

stock_rets, market = rets[chosen], rets[BENCHMARK]
port = risk.portfolio_returns(stock_rets, weights)
s = risk.summary(port, market, risk_free)

# ---------- KPI row ----------
c = st.columns(6)
c[0].metric("Annual return", f"{s['annual_return']:.1%}")
c[1].metric("Annual volatility", f"{s['annual_volatility']:.1%}")
c[2].metric("Sharpe ratio", f"{s['sharpe']:.2f}")
c[3].metric("Max drawdown", f"{s['max_drawdown']:.1%}")
c[4].metric("Beta vs KLCI", f"{s['beta']:.2f}")
var_h = risk.var_historical(port, confidence)
c[5].metric(f"1-day VaR {confidence:.0%}", f"RM {var_h * capital:,.0f}")

tab1, tab2, tab3, tab4 = st.tabs(["Performance", "Value at Risk", "Efficient frontier", "Correlation"])

with tab1:
    growth = pd.DataFrame({"Portfolio": (1 + port).cumprod(), "FBM KLCI": (1 + market).cumprod()})
    st.plotly_chart(px.line(growth, title="Growth of RM1"), width="stretch")
    wealth = (1 + port).cumprod()
    st.plotly_chart(px.area(wealth / wealth.cummax() - 1, title="Drawdown"), width="stretch")

with tab2:
    methods = {
        "Historical": risk.var_historical(port, confidence),
        "Parametric (normal)": risk.var_parametric(port, confidence),
        "Monte Carlo": risk.var_monte_carlo(stock_rets, weights, confidence),
        "Expected Shortfall (hist.)": risk.cvar_historical(port, confidence),
    }
    st.dataframe(pd.DataFrame({"1-day loss %": {k: f"{v:.2%}" for k, v in methods.items()},
                               "1-day loss RM": {k: f"{v * capital:,.0f}" for k, v in methods.items()}}))
    fig = px.histogram(port, nbins=100, title="Distribution of daily returns")
    fig.add_vline(x=-var_h, line_color="red", annotation_text=f"VaR {confidence:.0%}")
    st.plotly_chart(fig, width="stretch")
    bt = risk.backtest_var(port, 250, confidence)
    st.subheader("Backtest (rolling 250-day historical VaR)")
    st.write(f"Breaches: **{bt['breaches']}** of {bt['days']} days = **{bt['breach_rate']:.2%}** "
             f"(expected {bt['expected_rate']:.0%}). Kupiec p-value **{bt['kupiec_p_value']:.3f}** → "
             + ("model **accepted**" if bt["model_ok_at_5pct"] else "model **rejected**") + " at 5% significance.")
    ser = bt["series"]
    fig = go.Figure()
    fig.add_scatter(x=ser.index, y=ser["ret"], mode="lines", name="return", line=dict(width=1))
    fig.add_scatter(x=ser.index, y=-ser["var"], mode="lines", name="-VaR")
    fig.add_scatter(x=ser.index[ser["breach"]], y=ser["ret"][ser["breach"]], mode="markers",
                    name="breach", marker=dict(color="red", size=5))
    st.plotly_chart(fig, width="stretch")

with tab3:
    if len(chosen) < 2:
        st.info("Pick at least two stocks to build a frontier.")
    else:
        fr = risk.random_portfolios(stock_rets, 5000, risk_free)
        best = fr.loc[fr["sharpe"].idxmax()]
        fig = px.scatter(fr, x="volatility", y="return", color="sharpe", title="5,000 random portfolios")
        fig.add_scatter(x=[best["volatility"]], y=[best["return"]], mode="markers", name="Max Sharpe",
                        marker=dict(symbol="star", size=16, color="red"))
        st.plotly_chart(fig, width="stretch")
        st.write("Max-Sharpe weights")
        st.dataframe(best[chosen].rename(index=STOCKS).map(lambda v: f"{v:.1%}"))

with tab4:
    corr = stock_rets.rename(columns=STOCKS).corr()
    st.plotly_chart(px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1),
                    width="stretch")
