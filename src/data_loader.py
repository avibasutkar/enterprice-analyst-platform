"""
data_loader.py
---------------
Handles ingestion of user-uploaded CSV / Excel datasets and provides
basic dataset metadata used throughout the platform.
"""

import os
import pandas as pd

from src.utils import get_logger, ensure_dir, human_readable_bytes

LOGGER = get_logger(__name__)

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")


class DataLoaderError(Exception):
    """Raised when a dataset cannot be loaded."""


def load_dataset(uploaded_file) -> pd.DataFrame:
    """
    Load a dataset from a Streamlit UploadedFile (or a plain file path)
    into a pandas DataFrame. Supports CSV and Excel formats.

    Args:
        uploaded_file: A Streamlit `UploadedFile` object or a string path.

    Returns:
        A pandas DataFrame containing the loaded dataset.

    Raises:
        DataLoaderError: If the file type is unsupported or loading fails.
    """
    try:
        # Determine file name whether it's a path or an UploadedFile
        if isinstance(uploaded_file, str):
            file_name = uploaded_file
        else:
            file_name = uploaded_file.name

        ext = os.path.splitext(file_name)[1].lower()

        if ext not in SUPPORTED_EXTENSIONS:
            raise DataLoaderError(
                f"Unsupported file type '{ext}'. Please upload a CSV or Excel file."
            )

        if ext == ".csv":
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        if df.empty:
            raise DataLoaderError("The uploaded file is empty.")

        LOGGER.info(f"Loaded dataset '{file_name}' with shape {df.shape}")
        return df

    except DataLoaderError:
        raise
    except Exception as exc:
        LOGGER.exception("Failed to load dataset")
        raise DataLoaderError(f"Could not read the uploaded file: {exc}") from exc


def save_raw_copy(df: pd.DataFrame, file_name: str, raw_dir: str = "data/raw") -> str:
    """
    Persist a copy of the raw uploaded dataset to disk for traceability.

    Args:
        df: The dataset to save.
        file_name: Original file name (used to derive the saved file name).
        raw_dir: Target directory for raw files.

    Returns:
        Path to the saved file.
    """
    ensure_dir(raw_dir)
    base_name = os.path.splitext(os.path.basename(file_name))[0]
    save_path = os.path.join(raw_dir, f"{base_name}.csv")
    df.to_csv(save_path, index=False)
    LOGGER.info(f"Raw dataset copy saved to {save_path}")
    return save_path


def get_dataset_info(df: pd.DataFrame) -> dict:
    """
    Compute basic metadata about a dataset: shape, dtypes, memory usage.

    Args:
        df: Input DataFrame.

    Returns:
        Dictionary of dataset metadata.
    """
    dtypes = df.dtypes.astype(str).to_dict()
    memory_usage = df.memory_usage(deep=True).sum()

    info = {
        "n_rows": int(df.shape[0]),
        "n_columns": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": dtypes,
        "memory_usage": human_readable_bytes(memory_usage),
        "numeric_columns": list(df.select_dtypes(include="number").columns),
        "categorical_columns": list(
            df.select_dtypes(include=["object", "category", "bool"]).columns
        ),
        "datetime_columns": list(df.select_dtypes(include="datetime").columns),
    }
    return info
