"""Streamlit forms for creating and editing records.
"""
import streamlit as st
from utils.data_loader import insert_record, update_record, load_all_records


def render_create_form(db_path: str):
    """Render a form to create a new record and insert into DB."""
    with st.form("create_record"):
        date = st.text_input("Date (YYYY-MM-DD)")
        diagnosis = st.text_input("Diagnosis")
        age = st.number_input("Age", min_value=0, max_value=120, value=30)
        gender = st.selectbox("Gender", options=["", "Male", "Female", "Other"]) 
        location = st.text_input("Location")
        notes = st.text_area("Notes")
        submitted = st.form_submit_button("Create")
        if submitted:
            payload = {"date": date, "diagnosis": diagnosis, "age": age, "gender": gender, "location": location, "notes": notes}
            insert_record(db_path, payload)
            st.success("Record created")


def render_edit_form(db_path: str, record_id: int):
    """Render a form to edit an existing record. Loads values then updates."""
    records = load_all_records(db_path)
    rec = next((r for r in records if r.get("id") == record_id), None)
    if not rec:
        st.error("Record not found")
        return

    with st.form("edit_record"):
        date = st.text_input("Date (YYYY-MM-DD)", value=rec.get("date") or "")
        diagnosis = st.text_input("Diagnosis", value=rec.get("diagnosis") or "")
        age = st.number_input("Age", min_value=0, max_value=120, value=rec.get("age") or 30)
        gender = st.selectbox("Gender", options=["", "Male", "Female", "Other"], index=(0 if not rec.get("gender") else (1 if rec.get("gender")=="Male" else 2)))
        location = st.text_input("Location", value=rec.get("location") or "")
        notes = st.text_area("Notes", value=rec.get("notes") or "")
        submitted = st.form_submit_button("Save")
        if submitted:
            updates = {"date": date, "diagnosis": diagnosis, "age": age, "gender": gender, "location": location, "notes": notes}
            update_record(db_path, record_id, updates)
            st.success("Record updated")
