"""Forecasting helpers using Prophet for time-series forecasting.

Exposes a small helper to forecast counts for a selected diagnosis.
"""
import pandas as pd
from prophet import Prophet
import plotly.graph_objects as go


def _prepare_timeseries(df: pd.DataFrame, diagnosis: str) -> pd.DataFrame:
    """Aggregate monthly counts for a given diagnosis into Prophet format."""
    df = df.copy()
    # Try to coerce date column
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["diagnosis"] == diagnosis].dropna(subset=["date"])
    if df.empty:
        return pd.DataFrame(columns=["ds", "y"])
    df["ds"] = df["date"].dt.to_period("M").dt.to_timestamp()
    series = df.groupby("ds").size().reset_index(name="y")
    return series


def forecast_diagnosis(df: pd.DataFrame, diagnosis: str, periods_years: int = 2):
    """Return a Plotly figure showing historical counts and Prophet forecast.

    periods_years: how many years into the future to forecast.
    """
    ts = _prepare_timeseries(df, diagnosis)
    if ts.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data for selected diagnosis", xref="paper", yref="paper", showarrow=False)
        return fig

    m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
    m.fit(ts)

    periods = periods_years * 12
    future = m.make_future_dataframe(periods=periods, freq="M")
    forecast = m.predict(future)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts["ds"], y=ts["y"], mode="lines+markers", name="historical"))
    fig.add_trace(go.Scatter(x=forecast["ds"], y=forecast["yhat"], mode="lines", name="forecast"))
    fig.update_layout(title=f"Forecast for {diagnosis}", xaxis_title="Date", yaxis_title="Count")
    return fig
