"""Visualization helpers using Plotly for interactive charts.
"""
import pandas as pd
import plotly.express as px


def plot_diagnoses_over_time(df: pd.DataFrame):
    """Plot counts of diagnoses over time (yearly)."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]) 
    df["year"] = df["date"].dt.year
    counts = df.groupby("year")["diagnosis"].count().reset_index(name="count")
    fig = px.line(counts, x="year", y="count", title="Diagnoses per Year")
    return fig


def plot_distribution(df: pd.DataFrame, by: str = "age"):
    """Generic distribution plot for a numeric or categorical field."""
    if df.empty or by not in df.columns:
        return px.scatter()
    if pd.api.types.is_numeric_dtype(df[by]):
        fig = px.histogram(df, x=by, nbins=20, title=f"Distribution by {by}")
    else:
        top = df[by].value_counts().reset_index().rename(columns={"index": by, by: "count"}).head(20)
        fig = px.bar(top, x=by, y="count", title=f"Distribution by {by}")
    return fig


def plot_top_diagnoses(df: pd.DataFrame, top_n: int = 10):
    """Plot top N diagnoses as a bar chart."""
    top = df["diagnosis"].value_counts().head(top_n).reset_index()
    top.columns = ["diagnosis", "count"]
    fig = px.bar(top, x="diagnosis", y="count", title="Top Diagnoses")
    fig.update_layout(xaxis_tickangle=-45)
    return fig
