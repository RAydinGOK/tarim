import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path(__file__).with_name("agrotrack.db")

def connect():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with connect() as c:
        c.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE IF NOT EXISTS batches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_code TEXT NOT NULL UNIQUE,
            variety TEXT NOT NULL DEFAULT 'Starking',
            harvest_at TEXT NOT NULL,
            orchard TEXT,
            maturity_index REAL,
            initial_firmness REAL,
            initial_weight_g REAL,
            packaging TEXT,
            notes TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS readings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id INTEGER NOT NULL,
            recorded_at TEXT NOT NULL,
            stage TEXT NOT NULL,
            temperature_c REAL NOT NULL,
            relative_humidity_pct REAL,
            location TEXT,
            source TEXT DEFAULT 'manual',
            sensor_id TEXT,
            FOREIGN KEY(batch_id) REFERENCES batches(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS quality_checks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id INTEGER NOT NULL,
            checked_at TEXT NOT NULL,
            firmness REAL,
            weight_g REAL,
            color_score REAL,
            decay_pct REAL,
            visual_score REAL,
            notes TEXT,
            FOREIGN KEY(batch_id) REFERENCES batches(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS calibrations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            model_name TEXT NOT NULL,
            target_definition TEXT NOT NULL,
            training_batches INTEGER NOT NULL,
            mae_days REAL,
            r2 REAL,
            parameters_json TEXT NOT NULL,
            validation_note TEXT
        );
        """)
        c.commit()

def add_batch(data):
    with connect() as c:
        c.execute("""INSERT INTO batches
        (batch_code,variety,harvest_at,orchard,maturity_index,initial_firmness,
         initial_weight_g,packaging,notes)
        VALUES (:batch_code,:variety,:harvest_at,:orchard,:maturity_index,
         :initial_firmness,:initial_weight_g,:packaging,:notes)""", data)
        c.commit()

def add_reading(data):
    with connect() as c:
        c.execute("""INSERT INTO readings
        (batch_id,recorded_at,stage,temperature_c,relative_humidity_pct,
         location,source,sensor_id)
        VALUES (:batch_id,:recorded_at,:stage,:temperature_c,:relative_humidity_pct,
         :location,:source,:sensor_id)""", data)
        c.commit()

def add_quality(data):
    with connect() as c:
        c.execute("""INSERT INTO quality_checks
        (batch_id,checked_at,firmness,weight_g,color_score,decay_pct,visual_score,notes)
        VALUES (:batch_id,:checked_at,:firmness,:weight_g,:color_score,:decay_pct,
         :visual_score,:notes)""", data)
        c.commit()

def batches_df():
    with connect() as c:
        return pd.read_sql_query("SELECT * FROM batches ORDER BY harvest_at DESC", c)

def readings_df(batch_id=None):
    q = """SELECT r.*, b.batch_code FROM readings r JOIN batches b ON b.id=r.batch_id"""
    params = ()
    if batch_id is not None:
        q += " WHERE r.batch_id=?"
        params = (int(batch_id),)
    q += " ORDER BY r.recorded_at"
    with connect() as c:
        return pd.read_sql_query(q, c, params=params)

def quality_df(batch_id=None):
    q = """SELECT q.*, b.batch_code FROM quality_checks q JOIN batches b ON b.id=q.batch_id"""
    params = ()
    if batch_id is not None:
        q += " WHERE q.batch_id=?"
        params = (int(batch_id),)
    q += " ORDER BY q.checked_at"
    with connect() as c:
        return pd.read_sql_query(q, c, params=params)

def save_calibration(model_name, target_definition, n, mae, r2, params, note):
    with connect() as c:
        c.execute("""INSERT INTO calibrations
        (model_name,target_definition,training_batches,mae_days,r2,parameters_json,validation_note)
        VALUES (?,?,?,?,?,?,?)""",
        (model_name,target_definition,n,mae,r2,params,note))
        c.commit()
