"""
model_trainer.py
------------------
Trains multiple classification or regression models automatically
based on the detected task type, returning fitted model objects
ready for evaluation.
"""

import warnings
import pandas as pd

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGBOOST = True
except (ImportError, OSError):
    XGBClassifier = None
    XGBRegressor = None
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LIGHTGBM = True
except (ImportError, OSError):
    LGBMClassifier = None
    LGBMRegressor = None
    HAS_LIGHTGBM = False

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    HAS_CATBOOST = True
except (ImportError, OSError):
    CatBoostClassifier = None
    CatBoostRegressor = None
    HAS_CATBOOST = False

from src.utils import get_logger

LOGGER = get_logger(__name__)
warnings.filterwarnings("ignore")


def get_classification_models() -> dict:
    """
    Build the dictionary of classification models to train.

    Returns:
        Dict mapping model name -> unfitted sklearn-compatible estimator.
    """
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, random_state=42, n_jobs=1
        ),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            eval_metric="logloss", random_state=42, verbosity=0, n_jobs=1
        )
    if HAS_LIGHTGBM:
        models["LightGBM"] = LGBMClassifier(random_state=42, verbose=-1, n_jobs=1)
    if HAS_CATBOOST:
        models["CatBoost"] = CatBoostClassifier(
            verbose=0, random_state=42, allow_writing_files=False, thread_count=1
        )

    fallback_candidates = [
        ("HistGradientBoosting", HistGradientBoostingClassifier(random_state=42)),
        ("Gradient Boosting", GradientBoostingClassifier(random_state=42)),
        ("Extra Trees", ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=1)),
    ]
    for name, est in fallback_candidates:
        if len(models) >= 6:
            break
        models[name] = est
    return models


def get_regression_models() -> dict:
    """
    Build the dictionary of regression models to train.

    Returns:
        Dict mapping model name -> unfitted sklearn-compatible estimator.
    """
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, random_state=42, n_jobs=1
        ),
    }
    if HAS_XGBOOST:
        models["XGBoost Regressor"] = XGBRegressor(
            random_state=42, verbosity=0, n_jobs=1
        )
    if HAS_LIGHTGBM:
        models["LightGBM Regressor"] = LGBMRegressor(
            random_state=42, verbose=-1, n_jobs=1
        )
    if HAS_CATBOOST:
        models["CatBoost Regressor"] = CatBoostRegressor(
            verbose=0, random_state=42, allow_writing_files=False, thread_count=1
        )

    fallback_candidates = [
        ("HistGradientBoosting Regressor", HistGradientBoostingRegressor(random_state=42)),
        ("Gradient Boosting Regressor", GradientBoostingRegressor(random_state=42)),
        (
            "Extra Trees Regressor",
            ExtraTreesRegressor(n_estimators=150, random_state=42, n_jobs=1),
        ),
    ]
    for name, est in fallback_candidates:
        if len(models) >= 6:
            break
        models[name] = est
    return models


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task_type: str,
    progress_callback=None,
) -> dict:
    """
    Train every candidate model for the given task type.

    Args:
        X_train: Training features.
        y_train: Training target.
        task_type: "classification" or "regression".
        progress_callback: Optional callable(model_name, idx, total) invoked
            after each model finishes training, useful for Streamlit
            progress bars.

    Returns:
        Dict mapping model name -> fitted model object. Models that fail
        to train are skipped with a logged warning.
    """
    models = (
        get_classification_models()
        if task_type == "classification"
        else get_regression_models()
    )

    fitted_models = {}
    total = len(models)

    for idx, (name, model) in enumerate(models.items(), start=1):
        try:
            LOGGER.info(f"Training {name}...")
            model.fit(X_train, y_train)
            fitted_models[name] = model
        except Exception as exc:
            LOGGER.warning(f"Skipping {name} due to training error: {exc}")
        finally:
            if progress_callback:
                progress_callback(name, idx, total)

    if not fitted_models:
        raise RuntimeError("All models failed to train. Check your dataset.")

    return fitted_models
