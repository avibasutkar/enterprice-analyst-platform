"""
preprocessing.py
-----------------
Data preprocessing pipeline: missing value handling, categorical
encoding, feature scaling, and train/test split. Also performs
automatic classification / regression task detection.
"""

from typing import Tuple

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer

from src.utils import get_logger, detect_task_type

LOGGER = get_logger(__name__)


class Preprocessor:
    """
    Encapsulates the full preprocessing pipeline so that the same
    transformations (encoders, scaler, imputers) can be re-applied to
    new data at prediction time.
    """

    def __init__(self):
        self.numeric_imputer = None
        self.categorical_imputer = None
        self.label_encoders = {}
        self.target_encoder = None
        self.scaler = None
        self.numeric_columns = []
        self.categorical_columns = []
        self.feature_columns = []
        self.task_type = None
        self.target_column = None

    # ------------------------------------------------------------------
    def fit_transform(
        self, df: pd.DataFrame, target_column: str, test_size: float = 0.2
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Fit the preprocessing pipeline on the dataset and return a
        train/test split ready for modeling.

        Args:
            df: Raw input DataFrame.
            target_column: Name of the target column.
            test_size: Fraction of data reserved for the test set.

        Returns:
            X_train, X_test, y_train, y_test
        """
        df = df.copy()
        self.target_column = target_column

        # Drop rows with missing target
        df = df.dropna(subset=[target_column])

        y_raw = df[target_column]
        X = df.drop(columns=[target_column])

        self.task_type = detect_task_type(y_raw)
        LOGGER.info(f"Detected task type: {self.task_type}")

        self.numeric_columns = X.select_dtypes(include="number").columns.tolist()
        self.categorical_columns = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        # --- Impute missing values ---
        if self.numeric_columns:
            self.numeric_imputer = SimpleImputer(strategy="median")
            X[self.numeric_columns] = self.numeric_imputer.fit_transform(
                X[self.numeric_columns]
            )

        if self.categorical_columns:
            self.categorical_imputer = SimpleImputer(strategy="most_frequent")
            X[self.categorical_columns] = self.categorical_imputer.fit_transform(
                X[self.categorical_columns]
            )

        # --- Encode categorical features ---
        for col in self.categorical_columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders[col] = le

        # --- Encode target if classification with non-numeric labels ---
        if self.task_type == "classification" and not pd.api.types.is_numeric_dtype(
            y_raw
        ):
            self.target_encoder = LabelEncoder()
            y = pd.Series(
                self.target_encoder.fit_transform(y_raw.astype(str)), index=y_raw.index
            )
        else:
            y = y_raw

        self.feature_columns = X.columns.tolist()

        # --- Scale numeric features ---
        if self.numeric_columns:
            self.scaler = StandardScaler()
            X[self.numeric_columns] = self.scaler.fit_transform(X[self.numeric_columns])

        # --- Train/test split ---
        stratify = None
        if self.task_type == "classification":
            class_counts = y.value_counts()
            if not class_counts.empty and class_counts.min() >= 2:
                stratify = y
            else:
                LOGGER.warning(
                    "Skipping stratified split because at least one class has fewer than 2 samples."
                )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify
        )

        LOGGER.info(
            f"Preprocessing complete. Train shape: {X_train.shape}, "
            f"Test shape: {X_test.shape}"
        )

        return X_train, X_test, y_train, y_test

    # ------------------------------------------------------------------
    def transform_new(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply a previously-fitted preprocessing pipeline to new
        (unseen) data, e.g. for single-record predictions.

        Args:
            df: New raw data with the same feature columns used in fit.

        Returns:
            Transformed feature DataFrame ready for model prediction.
        """
        df = df.copy()

        for col in self.numeric_columns:
            if col not in df.columns:
                df[col] = 0

        for col in self.categorical_columns:
            if col not in df.columns:
                df[col] = "missing"

        if self.numeric_columns and self.numeric_imputer is not None:
            df[self.numeric_columns] = self.numeric_imputer.transform(
                df[self.numeric_columns]
            )

        if self.categorical_columns and self.categorical_imputer is not None:
            df[self.categorical_columns] = self.categorical_imputer.transform(
                df[self.categorical_columns]
            )

        for col in self.categorical_columns:
            le = self.label_encoders[col]
            df[col] = df[col].astype(str).map(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )
            df[col] = le.transform(df[col])

        if self.numeric_columns and self.scaler is not None:
            df[self.numeric_columns] = self.scaler.transform(df[self.numeric_columns])

        return df[self.feature_columns]

    # ------------------------------------------------------------------
    def decode_target(self, y_encoded):
        """Convert encoded target predictions back to original labels."""
        if self.target_encoder is not None:
            return self.target_encoder.inverse_transform(y_encoded)
        return y_encoded
