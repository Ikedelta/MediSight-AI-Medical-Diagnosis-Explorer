"""MediSight AI - Streamlit application entrypoint.

Wires together data, RAG engine, visualization and forms.
"""
from pathlib import Path
import streamlit as st
import pandas as pd

from utils.data_loader import init_db, load_all_records, ingest_csv_to_db
from utils.rag_engine import RAGEngine
from utils.visualizer import (
    plot_diagnoses_over_time,
    plot_distribution,
    plot_top_diagnoses,
)
from utils.forecast import forecast_diagnosis
from utils.forms import render_create_form, render_edit_form


DB_PATH = Path("data") / "medisight.db"


def ensure_db():
    """Ensure the database exists and is initialized."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    init_db(str(DB_PATH))


def main():
    st.set_page_config(page_title="MediSight AI", layout="wide")
    ensure_db()

    st.title("MediSight AI — Medical Diagnosis Explorer")

    # Sidebar: CSV ingestion and record creation
    with st.sidebar:
        st.header("Data")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            df_upload = pd.read_csv(uploaded)
            st.subheader("Preview")
            st.dataframe(df_upload.head())
            if st.button("Ingest CSV (try auto-map)"):
                ingest_csv_to_db(df_upload, str(DB_PATH))
                st.success("CSV ingested into local DB")

        if st.button("Create New Record"):
            render_create_form(str(DB_PATH))

    # Load data
    records = load_all_records(str(DB_PATH))
    df = pd.DataFrame(records)
    if df.empty:
        st.warning("No records found. Upload a CSV or create a record.")
    else:
        st.subheader("Data Preview")
        st.dataframe(df.head(200))

    # Analytics and forecasting layout
    col1, col2 = st.columns((2, 1))

    with col1:
        st.header("Analytics Dashboard")
        if not df.empty:
            diagnoses = st.multiselect("Filter diagnoses", options=sorted(df["diagnosis"].dropna().unique()), default=None)
            filt = df if not diagnoses else df[df["diagnosis"].isin(diagnoses)]

            fig_time = plot_diagnoses_over_time(filt)
            st.plotly_chart(fig_time, use_container_width=True)

            fig_age = plot_distribution(filt, by="age")
            st.plotly_chart(fig_age, use_container_width=True)

            fig_top = plot_top_diagnoses(filt)
            st.plotly_chart(fig_top, use_container_width=True)

    with col2:
        st.header("Forecasting")
        if not df.empty:
            diag = st.selectbox("Diagnosis to forecast", options=sorted(df["diagnosis"].dropna().unique()))
            years = st.slider("Years to forecast", 1, 5, 2)
            if st.button("Run Forecast"):
                fig_fc = forecast_diagnosis(df, diag, periods_years=years)
                st.plotly_chart(fig_fc, use_container_width=True)

    st.markdown("---")
    st.header("Ask MediSight (Natural Language)")
    query = st.text_input("Ask a medical data question…")
    if st.button("Ask") and query:
        try:
            rag = RAGEngine()
            texts = []
            ids = []
            for r in records:
                rid = r.get("id")
                txt = f"Date: {r.get('date')} | Diagnosis: {r.get('diagnosis')} | Age: {r.get('age')} | Gender: {r.get('gender')} | Location: {r.get('location')} | Notes: {r.get('notes', '')}"
                texts.append(txt)
                ids.append(rid)

            if texts:
                rag.build_index(texts, ids)
                answer, evidence = rag.answer_query(query, top_k=5)
                st.subheader("Answer")
                st.write(answer)
                st.subheader("Evidence")
                for ev in evidence:
                    st.markdown(f"- {ev}")
        except Exception as e:
            st.error(f"RAG Error: {str(e)}. Check your internet connection or OPENAI_API_KEY.")

    st.markdown("---")
    st.header("Record Management")
    if not df.empty:
        sel = st.selectbox("Select record to edit", options=df["id"].tolist())
        if st.button("Edit selected"):
            render_edit_form(str(DB_PATH), sel)


if __name__ == "__main__":
    main()
