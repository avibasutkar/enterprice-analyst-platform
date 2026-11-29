"""
database.py
------------
SQLite persistence layer for the Enterprise Predictive Analytics
Platform. Stores uploaded file metadata, model results, and overall
user/session history so previous sessions can be reviewed.
"""

import os
import sqlite3
import json
from datetime import datetime

from src.utils import get_logger, ensure_dir, get_writable_path

LOGGER = get_logger(__name__)


def get_default_db_path() -> str:
    """Resolve a writable SQLite database path for local or serverless execution."""
    return os.environ.get("EPAP_DB_PATH") or get_writable_path("database", "app.db")


DB_PATH = get_default_db_path()


def get_connection(db_path: str = None) -> sqlite3.Connection:
    """Open (and ensure existence of) the SQLite database connection."""
    resolved_path = db_path or get_default_db_path()
    parent_dir = os.path.dirname(resolved_path)
    if parent_dir:
        ensure_dir(parent_dir)
    conn = sqlite3.connect(resolved_path, check_same_thread=False)
    return conn


def init_db(db_path: str = None) -> None:
    """
    Initialize database tables if they do not already exist.

    Tables:
        datasets       - metadata about each uploaded dataset
        model_results  - metrics for each trained model run
        history        - high-level log of user actions/sessions
    """
    conn = get_connection(db_path)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_name TEXT,
            n_rows INTEGER,
            n_columns INTEGER,
            uploaded_at TEXT
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS model_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id INTEGER,
            model_name TEXT,
            task_type TEXT,
            metrics TEXT,
            is_best INTEGER,
            trained_at TEXT,
            FOREIGN KEY (dataset_id) REFERENCES datasets (id)
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            action TEXT,
            details TEXT,
            created_at TEXT
        )
        """
    )

    conn.commit()
    conn.close()
    LOGGER.info("Database initialized.")


def insert_dataset(file_name: str, n_rows: int, n_columns: int, db_path: str = None) -> int:
    """
    Insert a record for a newly uploaded dataset.

    Returns:
        The new dataset's row id.
    """
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO datasets (file_name, n_rows, n_columns, uploaded_at) VALUES (?, ?, ?, ?)",
        (file_name, n_rows, n_columns, datetime.now().isoformat()),
    )
    conn.commit()
    dataset_id = cur.lastrowid
    conn.close()
    log_history("dataset_upload", f"Uploaded '{file_name}' ({n_rows} rows, {n_columns} cols)", db_path)
    return dataset_id


def insert_model_results(
    dataset_id: int,
    results_df,
    task_type: str,
    best_model_name: str,
    db_path: str = None,
) -> None:
    """
    Insert evaluation results for every trained model tied to a dataset.

    Args:
        dataset_id: Foreign key referencing the datasets table.
        results_df: DataFrame from evaluation.evaluate_all_models (indexed by model name).
        task_type: "classification" or "regression".
        best_model_name: Name of the best-performing model.
        db_path: Path to the SQLite database file.
    """
    conn = get_connection(db_path)
    cur = conn.cursor()

    for model_name, row in results_df.iterrows():
        metrics_json = json.dumps(row.to_dict())
        is_best = 1 if model_name == best_model_name else 0
        cur.execute(
            """
            INSERT INTO model_results
                (dataset_id, model_name, task_type, metrics, is_best, trained_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (dataset_id, model_name, task_type, metrics_json, is_best, datetime.now().isoformat()),
        )

    conn.commit()
    conn.close()
    log_history(
        "model_training",
        f"Trained {len(results_df)} models for dataset_id={dataset_id}; best={best_model_name}",
        db_path,
    )


def log_history(action: str, details: str, db_path: str = None) -> None:
    """Record a generic action in the history table."""
    conn = get_connection(db_path)
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO history (action, details, created_at) VALUES (?, ?, ?)",
        (action, details, datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()


def get_all_datasets(db_path: str = None):
    """Return all dataset upload records as a list of dict rows."""
    conn = get_connection(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM datasets ORDER BY uploaded_at DESC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_model_results_for_dataset(dataset_id: int, db_path: str = None):
    """Return all model result records for a given dataset id."""
    conn = get_connection(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM model_results WHERE dataset_id = ? ORDER BY trained_at DESC",
        (dataset_id,),
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows


def get_full_history(db_path: str = None):
    """Return the complete action history, most recent first."""
    conn = get_connection(db_path)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("SELECT * FROM history ORDER BY created_at DESC")
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return rows
