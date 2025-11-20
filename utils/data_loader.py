"""Data loading and simple SQLite-backed storage for MediSight.

Provides: init_db, load_all_records, insert_record, update_record, ingest_csv_to_db
"""
import sqlite3
from datetime import datetime
from typing import Dict, List
import pandas as pd


SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT,
    diagnosis TEXT,
    age INTEGER,
    gender TEXT,
    location TEXT,
    notes TEXT
);
"""


def init_db(db_path: str):
    """Create DB and table if not exists."""
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def load_all_records(db_path: str) -> List[Dict]:
    """Return all records as list of dicts."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM records ORDER BY date DESC")
        rows = cur.fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def insert_record(db_path: str, payload: Dict) -> int:
    """Insert a record and return new id.

    Expects payload keys: date, diagnosis, age, gender, location, notes
    """
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO records (date, diagnosis, age, gender, location, notes) VALUES (?, ?, ?, ?, ?, ?)",
            (
                payload.get("date"),
                payload.get("diagnosis"),
                payload.get("age"),
                payload.get("gender"),
                payload.get("location"),
                payload.get("notes"),
            ),
        )
        conn.commit()
        return cur.lastrowid
    finally:
        conn.close()


def update_record(db_path: str, record_id: int, updates: Dict):
    """Update a record by id with given updates dict."""
    allowed = {"date", "diagnosis", "age", "gender", "location", "notes"}
    fields = [k for k in updates.keys() if k in allowed]
    if not fields:
        return
    set_clause = ", ".join([f"{f} = ?" for f in fields])
    values = [updates[f] for f in fields]
    values.append(record_id)
    conn = sqlite3.connect(db_path)
    try:
        cur = conn.cursor()
        cur.execute(f"UPDATE records SET {set_clause} WHERE id = ?", values)
        conn.commit()
    finally:
        conn.close()


def ingest_csv_to_db(df: pd.DataFrame, db_path: str):
    """Try to map common columns and ingest rows into DB.

    Mapping attempts: date, diagnosis, age, gender, location, notes
    """
    # normalize column names
    cols = {c.lower(): c for c in df.columns}

    def pick(names):
        for n in names:
            if n in cols:
                return cols[n]
        return None

    mapping = {
        "date": pick(["date", "diagnosis_date", "reported_date", "time"]),
        "diagnosis": pick(["diagnosis", "disease", "condition"]),
        "age": pick(["age", "patient_age"]),
        "gender": pick(["gender", "sex"]),
        "location": pick(["location", "region", "city"]),
        "notes": pick(["notes", "remark", "comment"]),
    }

    # Convert and insert
    for _, row in df.iterrows():
        payload = {
            "date": None,
            "diagnosis": None,
            "age": None,
            "gender": None,
            "location": None,
            "notes": None,
        }
        if mapping["date"]:
            payload["date"] = str(row.get(mapping["date"]))
        if mapping["diagnosis"]:
            payload["diagnosis"] = str(row.get(mapping["diagnosis"]))
        if mapping["age"]:
            try:
                payload["age"] = int(row.get(mapping["age"]))
            except Exception:
                payload["age"] = None
        if mapping["gender"]:
            payload["gender"] = str(row.get(mapping["gender"]))
        if mapping["location"]:
            payload["location"] = str(row.get(mapping["location"]))
        if mapping["notes"]:
            payload["notes"] = str(row.get(mapping["notes"]))

        # basic validation: require diagnosis
        if not payload["diagnosis"]:
            continue
        insert_record(db_path, payload)
