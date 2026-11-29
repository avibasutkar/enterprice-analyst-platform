"""
evaluation.py
--------------
Computes evaluation metrics for trained classification and regression
models, builds confusion matrices, and selects the best-performing
model automatically.
"""

import numpy as np
import pandas as pd

try:
    import plotly.figure_factory as ff
    HAS_PLOTLY = True
except ImportError:
    ff = None
    HAS_PLOTLY = False

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.utils import get_logger

LOGGER = get_logger(__name__)


def evaluate_classification_model(model, X_test, y_test) -> dict:
    """
    Compute classification metrics for a single fitted model.

    Args:
        model: A fitted classifier.
        X_test: Test features.
        y_test: True test labels.

    Returns:
        Dictionary of metric name -> value.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "F1 Score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
    }

    # ROC-AUC only valid for binary or when predict_proba is available
    try:
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)
            n_classes = len(np.unique(y_test))
            if n_classes == 2:
                metrics["ROC AUC"] = roc_auc_score(y_test, y_proba[:, 1])
            else:
                metrics["ROC AUC"] = roc_auc_score(
                    y_test, y_proba, multi_class="ovr", average="weighted"
                )
    except Exception as exc:
        LOGGER.warning(f"ROC-AUC could not be computed: {exc}")
        metrics["ROC AUC"] = np.nan

    return {k: round(v, 4) if pd.notna(v) else v for k, v in metrics.items()}


def evaluate_regression_model(model, X_test, y_test) -> dict:
    """
    Compute regression metrics for a single fitted model.

    Args:
        model: A fitted regressor.
        X_test: Test features.
        y_test: True test target values.

    Returns:
        Dictionary of metric name -> value.
    """
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2 Score": r2_score(y_test, y_pred),
    }
    return {k: round(v, 4) for k, v in metrics.items()}


def evaluate_all_models(
    fitted_models: dict, X_test, y_test, task_type: str
) -> pd.DataFrame:
    """
    Evaluate every fitted model and compile a comparison table.

    Args:
        fitted_models: Dict of model name -> fitted model.
        X_test: Test features.
        y_test: Test target.
        task_type: "classification" or "regression".

    Returns:
        DataFrame with one row per model and one column per metric.
    """
    rows = []
    for name, model in fitted_models.items():
        if task_type == "classification":
            metrics = evaluate_classification_model(model, X_test, y_test)
        else:
            metrics = evaluate_regression_model(model, X_test, y_test)
        metrics["Model"] = name
        rows.append(metrics)

    df = pd.DataFrame(rows).set_index("Model")
    return df


def get_best_model_name(results_df: pd.DataFrame, task_type: str) -> str:
    """
    Determine the best-performing model based on the primary metric
    for the task type (F1 Score for classification, R2 for regression).

    Args:
        results_df: Output of evaluate_all_models.
        task_type: "classification" or "regression".

    Returns:
        Name of the best model (index value of results_df).
    """
    primary_metric = "F1 Score" if task_type == "classification" else "R2 Score"
    if primary_metric not in results_df.columns:
        primary_metric = results_df.columns[0]
    return results_df[primary_metric].idxmax()


def get_confusion_matrix_chart(model, X_test, y_test, class_names=None):
    """
    Build a Plotly heatmap of the confusion matrix for a classifier.

    Args:
        model: Fitted classifier.
        X_test: Test features.
        y_test: True test labels.
        class_names: Optional list of class label names for axis ticks.

    Returns:
        Plotly Figure object or JSON-ready dict.
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    if class_names is None:
        class_names = [str(c) for c in sorted(np.unique(y_test))]

    if HAS_PLOTLY:
        fig = ff.create_annotated_heatmap(
            z=cm,
            x=list(class_names),
            y=list(class_names),
            colorscale="Blues",
            showscale=True,
        )
        fig.update_layout(
            title="Confusion Matrix",
            xaxis_title="Predicted",
            yaxis_title="Actual",
            height=450,
        )
        return fig

    labels = [str(c) for c in class_names]
    z_list = cm.tolist()
    return {
        "data": [
            {
                "type": "heatmap",
                "z": z_list,
                "x": labels,
                "y": labels,
                "colorscale": "Blues",
                "showscale": True,
                "text": z_list,
                "texttemplate": "%{text}",
            }
        ],
        "layout": {
            "title": {"text": "Confusion Matrix"},
            "xaxis": {"title": "Predicted"},
            "yaxis": {"title": "Actual", "autorange": "reversed"},
            "height": 450,
        },
    }
