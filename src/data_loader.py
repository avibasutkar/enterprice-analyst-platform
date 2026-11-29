"""
data_loader.py
---------------
Handles ingestion of user-uploaded CSV / Excel datasets and provides
basic dataset metadata used throughout the platform.
"""

import os
import pandas as pd

from src.utils import get_logger, ensure_dir, human_readable_bytes, get_writable_path

LOGGER = get_logger(__name__)

SUPPORTED_EXTENSIONS = (".csv", ".xlsx", ".xls")


class DataLoaderError(Exception):
    """Raised when a dataset cannot be loaded."""


def load_dataset(uploaded_file, file_name: str = None) -> pd.DataFrame:
    """
    Load a dataset from a Streamlit UploadedFile, file-like object, or a
    plain file path into a pandas DataFrame. Supports CSV and Excel formats.

    Args:
        uploaded_file: A Streamlit `UploadedFile` object, binary stream, or string path.
        file_name: Optional explicit file name when passing a stream without `.name`.

    Returns:
        A pandas DataFrame containing the loaded dataset.

    Raises:
        DataLoaderError: If the file type is unsupported or loading fails.
    """
    try:
        # Determine file name whether it's explicitly provided, a path, or an UploadedFile
        if file_name:
            resolved_name = file_name
        elif isinstance(uploaded_file, str):
            resolved_name = uploaded_file
        else:
            resolved_name = uploaded_file.name

        ext = os.path.splitext(resolved_name)[1].lower()

        if ext not in SUPPORTED_EXTENSIONS:
            raise DataLoaderError(
                f"Unsupported file type '{ext}'. Please upload a CSV or Excel file."
            )

        if hasattr(uploaded_file, "seek"):
            uploaded_file.seek(0)

        if ext == ".csv":
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        if df.empty:
            raise DataLoaderError("The uploaded file is empty.")

        LOGGER.info(f"Loaded dataset '{resolved_name}' with shape {df.shape}")
        return df

    except DataLoaderError:
        raise
    except Exception as exc:
        LOGGER.exception("Failed to load dataset")
        raise DataLoaderError(f"Could not read the uploaded file: {exc}") from exc


def save_raw_copy(df: pd.DataFrame, file_name: str, raw_dir: str = None) -> str:
    """
    Persist a copy of the raw uploaded dataset to disk for traceability.

    Args:
        df: The dataset to save.
        file_name: Original file name (used to derive the saved file name).
        raw_dir: Target directory for raw files.

    Returns:
        Path to the saved file.
    """
    target_dir = raw_dir or get_writable_path("data", "raw")
    ensure_dir(target_dir)
    base_name = os.path.splitext(os.path.basename(file_name))[0]
    save_path = os.path.join(target_dir, f"{base_name}.csv")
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
