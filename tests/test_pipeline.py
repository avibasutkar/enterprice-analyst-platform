"""
test_pipeline.py
------------------
Unit tests covering the core pipeline: data loading metadata,
validation checks, preprocessing, model training, and evaluation.
Run with: pytest tests/test_pipeline.py -v
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import data_loader, data_validator, preprocessing, model_trainer, evaluation
from src.utils import detect_task_type


@pytest.fixture
def classification_df():
    """A small synthetic classification dataset."""
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 70, n),
            "income": rng.normal(50000, 15000, n),
            "category": rng.choice(["A", "B", "C"], n),
            "target": rng.choice([0, 1], n),
        }
    )
    df.loc[0:5, "income"] = np.nan
    return df


@pytest.fixture
def regression_df():
    """A small synthetic regression dataset."""
    rng = np.random.default_rng(42)
    n = 200
    x = rng.normal(0, 1, n)
    df = pd.DataFrame(
        {
            "feature_1": x,
            "feature_2": rng.normal(5, 2, n),
            "category": rng.choice(["X", "Y"], n),
            "price": x * 10 + rng.normal(0, 1, n) + 100,
        }
    )
    return df


def test_detect_task_type_classification(classification_df):
    assert detect_task_type(classification_df["target"]) == "classification"


def test_detect_task_type_regression(regression_df):
    assert detect_task_type(regression_df["price"]) == "regression"


def test_get_dataset_info(classification_df):
    info = data_loader.get_dataset_info(classification_df)
    assert info["n_rows"] == 200
    assert info["n_columns"] == 4
    assert "income" in info["numeric_columns"]
    assert "category" in info["categorical_columns"]


def test_missing_values(classification_df):
    missing_df = data_validator.get_missing_values(classification_df)
    income_row = missing_df[missing_df["column"] == "income"].iloc[0]
    assert income_row["missing_count"] == 6


def test_duplicate_detection():
    df = pd.DataFrame({"a": [1, 1, 2], "b": [3, 3, 4]})
    result = data_validator.get_duplicate_rows(df)
    assert result["n_duplicates"] == 1


def test_validate_target_column_valid(classification_df):
    result = data_validator.validate_target_column(classification_df, "target")
    assert result["valid"] is True


def test_validate_target_column_invalid_constant():
    df = pd.DataFrame({"a": [1, 2, 3], "target": [1, 1, 1]})
    result = data_validator.validate_target_column(df, "target")
    assert result["valid"] is False


def test_preprocessing_classification(classification_df):
    pre = preprocessing.Preprocessor()
    X_train, X_test, y_train, y_test = pre.fit_transform(classification_df, "target")
    assert pre.task_type == "classification"
    assert X_train.shape[0] > 0
    assert X_test.shape[0] > 0
    assert not X_train.isnull().any().any()


def test_preprocessing_regression(regression_df):
    pre = preprocessing.Preprocessor()
    X_train, X_test, y_train, y_test = pre.fit_transform(regression_df, "price")
    assert pre.task_type == "regression"
    assert X_train.shape[1] == 3  # feature_1, feature_2, category


def test_model_training_classification(classification_df):
    pre = preprocessing.Preprocessor()
    X_train, X_test, y_train, y_test = pre.fit_transform(classification_df, "target")
    models = model_trainer.train_all_models(X_train, y_train, "classification")
    assert len(models) > 0
    results = evaluation.evaluate_all_models(models, X_test, y_test, "classification")
    assert "Accuracy" in results.columns
    best = evaluation.get_best_model_name(results, "classification")
    assert best in results.index


def test_model_training_regression(regression_df):
    pre = preprocessing.Preprocessor()
    X_train, X_test, y_train, y_test = pre.fit_transform(regression_df, "price")
    models = model_trainer.train_all_models(X_train, y_train, "regression")
    assert len(models) > 0
    results = evaluation.evaluate_all_models(models, X_test, y_test, "regression")
    assert "R2 Score" in results.columns
    best = evaluation.get_best_model_name(results, "regression")
    assert best in results.index
    # Given the strong linear relationship, R2 should be reasonably high
    assert results.loc[best, "R2 Score"] > 0.5
