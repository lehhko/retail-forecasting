"""Streamlit dashboard: Rossmann Retail Inventory Forecasting.

A four-section application:
1. Overview               — chain-level KPIs and aggregate trends
2. Forecast               — per-store forecast with interactive controls
3. Model Comparison       — walk-forward metrics across models and stores
4. Inventory Decisions    — service-level-driven reorder recommendations
"""
from __future__ import annotations
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config — must be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Retail Forecasting — Rossmann",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_PATH = Path("data/processed/features_top10.parquet")
INTERIM_PATH = Path("data/interim/sales_top10.parquet")
MODELS_DIR = Path("models")

EXOG_COLS = [
    "Promo", "SchoolHoliday", "IsWeekend",
    "is_month_start", "is_month_end", "is_promo_weekend",
]


# ---------------------------------------------------------------------------
# Data & model loaders (cached)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_features() -> pd.DataFrame:
    df = pd.read_parquet(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


@st.cache_data(show_spinner=False)
def load_metrics() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = pd.read_csv(MODELS_DIR / "metrics_summary.csv")
    per_store = pd.read_csv(MODELS_DIR / "metrics_per_store.csv")
    per_fold = pd.read_csv(MODELS_DIR / "metrics_per_fold.csv")
    return summary, per_store, per_fold


@st.cache_resource(show_spinner=False)
def load_arima(store: int):
    return joblib.load(MODELS_DIR / f"store_{store}_arima.pkl")


@st.cache_resource(show_spinner=False)
def load_sarimax(store: int):
    return joblib.load(MODELS_DIR / f"store_{store}_sarimax.pkl")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def forecast_future_exog(feat: pd.DataFrame, store: int, horizon: int) -> pd.DataFrame:
    """Build a plausible exogenous matrix for the future horizon.

    Heuristic: reuse the known average Promo rate for the store and
    derive calendar flags from the actual future dates. For a production
    system this would be replaced with scheduled promo calendar.
    """
    s = feat.loc[feat["Store"] == store].sort_values("Date")
    last_date = s["Date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)

    promo_rate = float(s["Promo"].mean())
    school_rate = float(s["SchoolHoliday"].mean())

    rng = np.random.default_rng(seed=store)
    promo = rng.binomial(1, promo_rate, size=horizon)
    school = rng.binomial(1, school_rate, size=horizon)
    is_weekend = (future_dates.dayofweek >= 5).astype(int)

    exog = pd.DataFrame({
        "Date": future_dates,
        "Promo": promo,
        "SchoolHoliday": school,
        "IsWeekend": is_weekend,
        "is_month_start": future_dates.is_month_start.astype(int),
        "is_month_end": future_dates.is_month_end.astype(int),
        "is_promo_weekend": (promo * is_weekend).astype(int),
    })
    return exog


def compute_inventory(forecast: np.ndarray, service_level: float,
                      lead_time_days: int = 3) -> dict:
    """Translate a forecast into a reorder recommendation.

    Classic newsvendor-style formula:
        order_qty = mean_demand_over_lead_time + z * std_demand

    where z is the quantile of the standard normal matching the service
    level.
    """
    from scipy.stats import norm
    lead_window = forecast[:lead_time_days]
    mean_demand = lead_window.mean()
    std_demand = lead_window.std(ddof=0) if len(lead_window) > 1 else 0.0
    z = norm.ppf(service_level)
    safety_stock = z * std_demand
    order_qty = mean_demand * lead_time_days + safety_stock
    return {
        "mean_demand_per_day": float(mean_demand),
        "std_demand_per_day": float(std_demand),
        "safety_stock": float(max(safety_stock, 0)),
        "order_qty": float(max(order_qty, 0)),
        "service_level": service_level,
        "lead_time_days": lead_time_days,
    }


# ---------------------------------------------------------------------------
# Styling (minimal CSS — Streamlit components do the heavy lifting)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
  .block-container { padding-top: 2rem; padding-bottom: 2rem; }
  h1, h2, h3 { letter-spacing: -0.02em; }
  [data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar — navigation and global store selector
# ---------------------------------------------------------------------------
feat = load_features()
stores = sorted(feat["Store"].unique().tolist())

st.sidebar.title("📈 Retail Forecasting")
st.sidebar.caption("Rossmann top-10 stores")

page = st.sidebar.radio(
    "Section",
    ["Overview", "Forecast", "Model Comparison", "Inventory Decisions"],
    label_visibility="collapsed",
)
st.sidebar.divider()
store = st.sidebar.selectbox("Store", stores, index=0)
st.sidebar.caption(
    f"Data range: "
    f"{feat['Date'].min().date()} – {feat['Date'].max().date()}"
)

store_df = feat.loc[feat["Store"] == store].sort_values("Date").reset_index(drop=True)

# ===========================================================================
# PAGE 1 — OVERVIEW
# ===========================================================================
if page == "Overview":
    st.title("Chain overview")
    st.caption("Aggregated sales metrics across the top-10 Rossmann stores.")

    total_sales = feat["Sales"].sum()
    avg_daily = feat.groupby("Date")["Sales"].sum().mean()
    promo_lift = (feat.loc[feat["Promo"] == 1, "Sales"].mean() /
                  feat.loc[feat["Promo"] == 0, "Sales"].mean() - 1) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total sales, EUR", f"{total_sales/1e6:,.1f}M")
    c2.metric("Avg daily (chain)", f"{avg_daily:,.0f}")
    c3.metric("Promo lift", f"{promo_lift:+.1f}%")
    c4.metric("Stores analysed", len(stores))

    st.divider()

    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Daily total across top-10")
        daily = feat.groupby("Date")["Sales"].sum().reset_index()
        daily["MA30"] = daily["Sales"].rolling(30).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily["Date"], y=daily["Sales"],
                                 name="Daily", line=dict(width=0.7, color="#8a8a8a"),
                                 opacity=0.6))
        fig.add_trace(go.Scatter(x=daily["Date"], y=daily["MA30"],
                                 name="30-day MA", line=dict(width=2.5, color="#C8102E")))
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                          xaxis_title=None, yaxis_title="EUR",
                          legend=dict(orientation="h", y=1.05))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Store ranking")
        ranking = (feat.groupby("Store")["Sales"].sum()
                       .sort_values(ascending=True)
                       .reset_index())
        ranking["Sales_M"] = ranking["Sales"] / 1e6
        fig = px.bar(ranking, x="Sales_M", y="Store", orientation="h",
                     color="Sales_M", color_continuous_scale="Reds",
                     labels={"Sales_M": "EUR, millions", "Store": ""})
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                          coloraxis_showscale=False, yaxis_type="category")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Weekly seasonality")
        dow = (feat.groupby("DayOfWeek")["Sales"].mean().reset_index())
        dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        dow["Day"] = dow["DayOfWeek"].map(lambda i: dow_names[i - 1])
        fig = px.bar(dow, x="Day", y="Sales",
                     color="Sales", color_continuous_scale="Reds",
                     labels={"Sales": "Avg sales, EUR"})
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0),
                          coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Monthly pattern")
        monthly = feat.groupby("Month")["Sales"].mean().reset_index()
        fig = px.line(monthly, x="Month", y="Sales", markers=True,
                      labels={"Sales": "Avg sales, EUR"})
        fig.update_traces(line=dict(color="#C8102E", width=2.5),
                          marker=dict(size=9))
        fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0),
                          xaxis=dict(tickmode="linear"))
        st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# PAGE 2 — FORECAST
# ===========================================================================
elif page == "Forecast":
    st.title(f"Forecast — Store {store}")
    st.caption(
        "Interactive forecast for the selected store. "
        "Compare classical ARIMA against the SARIMAX model with exogenous "
        "regressors (promotions, school holidays, calendar flags)."
    )

    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        model_choice = st.selectbox("Model", ["SARIMAX", "AutoARIMA", "Both"],
                                    index=0)
    with c2:
        horizon = st.slider("Horizon (days)", 7, 60, 14, step=7)
    with c3:
        history_days = st.slider("History to display (days)", 60, 720, 180)

    # Build forecast
    sarimax_pred = None
    arima_pred = None

    try:
        if model_choice in ("SARIMAX", "Both"):
            bundle = load_sarimax(store)
            exog_future = forecast_future_exog(feat, store, horizon)
            sarimax_pred = bundle["model"].predict(
                horizon=horizon,
                exog_future=exog_future[bundle["exog_cols"]],
            )
        if model_choice in ("AutoARIMA", "Both"):
            arima = load_arima(store)
            arima_pred = arima.predict(horizon=horizon)
    except FileNotFoundError:
        st.error(
            "Trained models not found. Run "
            "`python -m src.models.train_final` first."
        )
        st.stop()

    # Chart
    hist = store_df.tail(history_days)
    last_date = store_df["Date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist["Date"], y=hist["Sales"], name="Actual",
        mode="lines", line=dict(color="#1f2937", width=1.5),
    ))
    if sarimax_pred is not None:
        fig.add_trace(go.Scatter(
            x=future_dates, y=sarimax_pred, name="SARIMAX forecast",
            mode="lines+markers",
            line=dict(color="#C8102E", width=2.5, dash="solid"),
            marker=dict(size=5),
        ))
    if arima_pred is not None:
        fig.add_trace(go.Scatter(
            x=future_dates, y=arima_pred, name="ARIMA forecast",
            mode="lines+markers",
            line=dict(color="#1e40af", width=2, dash="dash"),
            marker=dict(size=5),
        ))
    fig.add_vline(x=last_date, line_dash="dot", line_color="#9ca3af")
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis_title=None, yaxis_title="Sales, EUR",
                      legend=dict(orientation="h", y=1.08),
                      hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    # Forecast table
    st.subheader("Forecast values")
    table_data = {"Date": future_dates}
    if sarimax_pred is not None:
        table_data["SARIMAX"] = np.round(sarimax_pred, 0).astype(int)
    if arima_pred is not None:
        table_data["ARIMA"] = np.round(arima_pred, 0).astype(int)
    st.dataframe(pd.DataFrame(table_data), use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 3 — MODEL COMPARISON
# ===========================================================================
elif page == "Model Comparison":
    st.title("Model comparison")
    st.caption(
        "Walk-forward cross-validation results. "
        "Metrics averaged across folds; lower is better."
    )

    try:
        summary, per_store, per_fold = load_metrics()
    except FileNotFoundError:
        st.error("Metrics files not found. Run `python -m src.models.train` first.")
        st.stop()

    # Headline summary
    st.subheader("Chain-level summary")
    best = summary.sort_values("rmse").iloc[0]
    st.markdown(
        f"**Best model: `{best['model']}`** — "
        f"RMSE {best['rmse']:.0f}, MAE {best['mae']:.0f}, MAPE {best['mape']:.2f}%"
    )

    summary_display = summary.copy().sort_values("rmse")
    summary_display[["rmse", "mae"]] = summary_display[["rmse", "mae"]].round(0).astype(int)
    summary_display["mape"] = summary_display["mape"].round(2).astype(str) + " %"
    st.dataframe(summary_display, use_container_width=True, hide_index=True)

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("RMSE per store")
        fig = px.bar(per_store, x="store", y="rmse", color="model",
                     barmode="group",
                     color_discrete_map={
                         "SARIMAX": "#C8102E",
                         "AutoARIMA": "#1e40af",
                         "SeasonalNaive": "#9ca3af",
                     },
                     labels={"rmse": "RMSE", "store": "Store"})
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                          xaxis_type="category")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("MAPE per store")
        fig = px.bar(per_store, x="store", y="mape", color="model",
                     barmode="group",
                     color_discrete_map={
                         "SARIMAX": "#C8102E",
                         "AutoARIMA": "#1e40af",
                         "SeasonalNaive": "#9ca3af",
                     },
                     labels={"mape": "MAPE, %", "store": "Store"})
        fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0),
                          xaxis_type="category")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Per-fold RMSE distribution")
    fig = px.box(per_fold, x="model", y="rmse", color="model",
                 color_discrete_map={
                     "SARIMAX": "#C8102E",
                     "AutoARIMA": "#1e40af",
                     "SeasonalNaive": "#9ca3af",
                 },
                 points="all",
                 labels={"rmse": "RMSE across folds & stores", "model": ""})
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0),
                      showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


# ===========================================================================
# PAGE 4 — INVENTORY DECISIONS
# ===========================================================================
elif page == "Inventory Decisions":
    st.title(f"Inventory recommendation — Store {store}")
    st.caption(
        "Translate the forecast into a concrete reorder quantity using a "
        "service-level approach (standard newsvendor formula)."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        service_level = st.slider("Service level", 0.80, 0.99, 0.95, step=0.01,
                                  help="Probability of not stocking out")
    with c2:
        lead_time = st.slider("Lead time (days)", 1, 14, 3)
    with c3:
        horizon = st.slider("Forecast horizon", 7, 28, 14)

    # Run forecast
    try:
        bundle = load_sarimax(store)
        exog_future = forecast_future_exog(feat, store, horizon)
        forecast = bundle["model"].predict(
            horizon=horizon,
            exog_future=exog_future[bundle["exog_cols"]],
        )
    except FileNotFoundError:
        st.error("Trained SARIMAX model not found.")
        st.stop()

    inv = compute_inventory(forecast, service_level, lead_time)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg daily demand", f"{inv['mean_demand_per_day']:,.0f} EUR")
    c2.metric("Demand volatility (σ)", f"{inv['std_demand_per_day']:,.0f} EUR")
    c3.metric("Safety stock", f"{inv['safety_stock']:,.0f} EUR")
    c4.metric("Recommended order", f"{inv['order_qty']:,.0f} EUR",
              help=f"Covers {lead_time} days of lead time at {service_level:.0%} service level")

    st.divider()

    # Forecast viz with lead-time window highlighted
    last_date = store_df["Date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon)
    hist = store_df.tail(90)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["Date"], y=hist["Sales"], name="Actual",
                             mode="lines", line=dict(color="#1f2937", width=1.5)))
    fig.add_trace(go.Scatter(x=future_dates, y=forecast, name="Forecast",
                             mode="lines+markers",
                             line=dict(color="#C8102E", width=2.5),
                             marker=dict(size=5)))
    # Highlight lead-time window
    fig.add_vrect(x0=future_dates[0], x1=future_dates[min(lead_time - 1, horizon - 1)],
                  fillcolor="#C8102E", opacity=0.08, line_width=0,
                  annotation_text="Lead-time window", annotation_position="top left")
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=10, b=0),
                      xaxis_title=None, yaxis_title="Sales, EUR",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Inputs summary")
    st.json({
        "store": int(store),
        "service_level": round(service_level, 2),
        "lead_time_days": lead_time,
        "horizon_days": horizon,
        "forecast_mean": round(inv["mean_demand_per_day"], 1),
        "forecast_std": round(inv["std_demand_per_day"], 1),
        "recommended_order_EUR": round(inv["order_qty"], 1),
    })


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.sidebar.divider()
st.sidebar.caption(
    "Business Analytics in Python Environment · "
    "Plekhanov Russian University of Economics"
)
