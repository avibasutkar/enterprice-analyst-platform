"""
utils.py
--------
Shared utility functions used across the Enterprise Predictive Analytics
Platform: logging setup, task-type detection, safe model persistence,
and small formatting helpers.
"""

import os
import math
import json
import pickle
import logging
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
def get_logger(name: str = "epap") -> logging.Logger:
    """
    Create (or fetch) a configured logger instance.

    Args:
        name: Logger name.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


LOGGER = get_logger()


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------
def ensure_dir(path: str) -> None:
    """Create a directory if it does not already exist."""
    if path:
        os.makedirs(path, exist_ok=True)


def is_serverless_readonly() -> bool:
    """Return True when running on Vercel or when the working directory is read-only."""
    return bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV")) or not os.access(
        ".", os.W_OK
    )


def get_writable_path(*parts: str) -> str:
    """
    Resolve a writable file/directory path. Uses `/tmp/epap` on Vercel/read-only
    filesystems and relative workspace paths locally.
    """
    base_dir = os.environ.get("EPAP_DATA_DIR")
    if base_dir:
        return os.path.join(base_dir, *parts)
    if is_serverless_readonly():
        return os.path.join(tempfile.gettempdir(), "epap", *parts)
    return os.path.join(*parts)


def sanitize_for_json(value):
    """
    Recursively convert numpy/pandas types and non-finite floats (NaN/Inf)
    into strict JSON-serializable Python primitives.
    """
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        fval = float(value)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, np.ndarray):
        return [sanitize_for_json(v) for v in value.tolist()]
    if isinstance(value, pd.Series):
        return [sanitize_for_json(v) for v in value.tolist()]
    if isinstance(value, pd.DataFrame):
        return [sanitize_for_json(row) for row in value.to_dict(orient="records")]
    if isinstance(value, dict):
        return {str(k): sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_for_json(v) for v in value]
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return str(value)


def timestamp() -> str:
    """Return a filesystem-safe timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------------
# Task type detection
# ---------------------------------------------------------------------------
def detect_task_type(series: pd.Series) -> str:
    """
    Automatically determine whether a target column represents a
    classification or regression problem.

    Heuristic:
        - Non-numeric dtype            -> classification
        - Numeric with low cardinality
          relative to the dataset size -> classification
        - Otherwise                    -> regression

    Args:
        series: The target column as a pandas Series.

    Returns:
        "classification" or "regression"
    """
    series = series.dropna()

    if series.empty:
        raise ValueError("Target column has no non-null values.")

    if not pd.api.types.is_numeric_dtype(series):
        return "classification"

    n_unique = series.nunique()
    n_total = len(series)

    # Few unique values relative to dataset size -> treat as categorical
    if n_unique <= max(20, int(0.05 * n_total)) and n_unique <= 20:
        return "classification"

    return "regression"


# ---------------------------------------------------------------------------
# Model persistence
# ---------------------------------------------------------------------------
def save_pickle(obj, path: str) -> None:
    """Persist any Python object to disk using pickle."""
    ensure_dir(os.path.dirname(path))
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    LOGGER.info(f"Saved object to {path}")


def load_pickle(path: str):
    """Load a pickled Python object from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# JSON helpers (for storing metrics / metadata)
# ---------------------------------------------------------------------------
def save_json(data: dict, path: str) -> None:
    """Save a dictionary as a JSON file, converting numpy types safely."""
    ensure_dir(os.path.dirname(path))

    def _convert(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.ndarray,)):
            return o.tolist()
        return str(o)

    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=_convert)


def load_json(path: str) -> dict:
    """Load a dictionary from a JSON file."""
    with open(path, "r") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def human_readable_bytes(num_bytes: float) -> str:
    """Convert a byte count into a human readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if num_bytes < 1024:
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.2f} TB"


def safe_column_name(name: str) -> str:
    """Sanitize a column name for safe use as a SQLite column / file key."""
    return (
        str(name)
        .strip()
        .replace(" ", "_")
        .replace("-", "_")
        .replace(".", "_")
        .replace("/", "_")
    )
