"""
data_validator.py
------------------
Performs data quality validation: missing values, duplicate rows,
outlier detection, and data type inspection.
"""

import pandas as pd
import numpy as np

from src.utils import get_logger

LOGGER = get_logger(__name__)


def get_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the count and percentage of missing values per column.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with columns: column, missing_count, missing_percent.
    """
    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df) * 100).round(2)

    result = pd.DataFrame(
        {
            "column": df.columns,
            "missing_count": missing_count.values,
            "missing_percent": missing_percent.values,
        }
    ).sort_values("missing_count", ascending=False).reset_index(drop=True)

    return result


def get_duplicate_rows(df: pd.DataFrame) -> dict:
    """
    Identify duplicate rows in the dataset.

    Args:
        df: Input DataFrame.

    Returns:
        Dictionary with duplicate count, percentage and the duplicate rows.
    """
    duplicate_mask = df.duplicated()
    n_duplicates = int(duplicate_mask.sum())
    percent = round((n_duplicates / len(df)) * 100, 2) if len(df) else 0.0

    return {
        "n_duplicates": n_duplicates,
        "percent_duplicates": percent,
        "duplicate_rows": df[duplicate_mask],
    }


def detect_outliers_iqr(df: pd.DataFrame, columns: list = None) -> pd.DataFrame:
    """
    Detect outliers in numeric columns using the IQR method.

    Args:
        df: Input DataFrame.
        columns: Optional list of numeric columns to check. Defaults to
            all numeric columns.

    Returns:
        DataFrame summarizing outlier counts per column.
    """
    if columns is None:
        columns = df.select_dtypes(include="number").columns.tolist()

    records = []
    for col in columns:
        series = df[col].dropna()
        if series.empty:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = series[(series < lower_bound) | (series > upper_bound)]
        records.append(
            {
                "column": col,
                "n_outliers": len(outliers),
                "percent_outliers": round((len(outliers) / len(series)) * 100, 2),
                "lower_bound": round(lower_bound, 2),
                "upper_bound": round(upper_bound, 2),
            }
        )

    return pd.DataFrame(records).sort_values("n_outliers", ascending=False).reset_index(
        drop=True
    )


def get_dtype_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarize the inferred data type and cardinality of each column.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame with column, dtype, n_unique, and a suggested role
        (numeric / categorical / datetime / identifier).
    """
    records = []
    for col in df.columns:
        n_unique = df[col].nunique(dropna=True)
        dtype = str(df[col].dtype)

        if pd.api.types.is_numeric_dtype(df[col]):
            role = "numeric"
        elif pd.api.types.is_datetime64_any_dtype(df[col]):
            role = "datetime"
        elif n_unique == len(df):
            role = "identifier"
        else:
            role = "categorical"

        records.append(
            {
                "column": col,
                "dtype": dtype,
                "n_unique": int(n_unique),
                "suggested_role": role,
            }
        )

    return pd.DataFrame(records)


def validate_target_column(df: pd.DataFrame, target_column: str) -> dict:
    """
    Validate a chosen target column for suitability in modeling.

    Args:
        df: Input DataFrame.
        target_column: Name of the proposed target column.

    Returns:
        Dictionary with validity flag and message.
    """
    if target_column not in df.columns:
        return {"valid": False, "message": f"Column '{target_column}' not found."}

    series = df[target_column]
    n_missing = series.isnull().sum()

    if n_missing == len(series):
        return {"valid": False, "message": "Target column is entirely empty."}

    if series.nunique(dropna=True) <= 1:
        return {
            "valid": False,
            "message": "Target column has only one unique value; cannot model.",
        }

    if n_missing > 0:
        return {
            "valid": True,
            "message": f"Target has {n_missing} missing values which will be dropped.",
        }

    return {"valid": True, "message": "Target column looks valid."}


def run_full_validation(df: pd.DataFrame) -> dict:
    """
    Run all validation checks at once and bundle results.

    Args:
        df: Input DataFrame.

    Returns:
        Dictionary containing all validation results.
    """
    return {
        "missing_values": get_missing_values(df),
        "duplicates": get_duplicate_rows(df),
        "outliers": detect_outliers_iqr(df),
        "dtype_summary": get_dtype_summary(df),
    }
