"""
explainability.py
-------------------
Explainable AI utilities: native feature importance extraction and
SHAP-based explanations for model predictions.
"""

import numpy as np
import pandas as pd
import plotly.express as px
import shap

from src.utils import get_logger

LOGGER = get_logger(__name__)


def get_feature_importance(model, feature_names: list) -> pd.DataFrame:
    """
    Extract native feature importance (or coefficients) from a fitted
    model, when available.

    Args:
        model: A fitted sklearn-compatible model.
        feature_names: List of feature column names matching the model's
            training data.

    Returns:
        DataFrame sorted by descending importance, or an empty DataFrame
        if the model does not expose importance information.
    """
    importances = None

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        coef = model.coef_
        importances = np.abs(coef[0]) if coef.ndim > 1 else np.abs(coef)

    if importances is None:
        return pd.DataFrame()

    df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    return df


def get_feature_importance_chart(importance_df: pd.DataFrame, top_n: int = 15):
    """
    Build a horizontal bar chart of feature importances.

    Args:
        importance_df: Output of get_feature_importance.
        top_n: Number of top features to display.

    Returns:
        Plotly Figure object, or None if importance_df is empty.
    """
    if importance_df.empty:
        return None

    top_df = importance_df.head(top_n).sort_values("importance")
    fig = px.bar(
        top_df,
        x="importance",
        y="feature",
        orientation="h",
        title=f"Top {min(top_n, len(top_df))} Feature Importances",
    )
    fig.update_layout(height=450)
    return fig


def compute_shap_values(model, X_sample: pd.DataFrame):
    """
    Compute SHAP values for a fitted model using the most appropriate
    SHAP explainer available (TreeExplainer for tree models, falling
    back to a generic Explainer otherwise).

    Args:
        model: A fitted model.
        X_sample: A (small) sample of feature data to explain. Large
            datasets should be subsampled before calling this function
            for performance reasons.

    Returns:
        A shap.Explanation object.
    """
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_sample)
    except Exception:
        LOGGER.info("Falling back to generic SHAP Explainer (non-tree model).")
        explainer = shap.Explainer(model.predict, X_sample)
        shap_values = explainer(X_sample)

    return shap_values


def get_shap_summary_chart(shap_values, X_sample: pd.DataFrame, max_display: int = 15):
    """
    Build a SHAP summary (beeswarm-equivalent) bar chart of mean
    absolute SHAP values per feature, rendered with Plotly for
    consistency with the rest of the dashboard.

    Args:
        shap_values: Output of compute_shap_values.
        X_sample: The same feature sample passed to compute_shap_values.
        max_display: Number of top features to display.

    Returns:
        Plotly Figure object.
    """
    values = shap_values.values

    # For multi-class classification, average absolute value across classes
    if values.ndim == 3:
        values = np.abs(values).mean(axis=2)

    mean_abs_shap = np.abs(values).mean(axis=0)
    importance_df = pd.DataFrame(
        {"feature": X_sample.columns, "mean_abs_shap": mean_abs_shap}
    ).sort_values("mean_abs_shap", ascending=False).head(max_display)

    fig = px.bar(
        importance_df.sort_values("mean_abs_shap"),
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        title="SHAP Feature Impact (Mean |SHAP value|)",
    )
    fig.update_layout(height=450)
    return fig


def explain_single_prediction(model, instance: pd.DataFrame, feature_names: list) -> pd.DataFrame:
    """
    Generate a human-readable, per-feature SHAP explanation for a
    single prediction instance.

    Args:
        model: Fitted model.
        instance: Single-row DataFrame representing the record to explain.
        feature_names: List of feature names corresponding to instance columns.

    Returns:
        DataFrame of feature, value, and shap_contribution, sorted by
        absolute contribution.
    """
    shap_values = compute_shap_values(model, instance)
    values = shap_values.values

    if values.ndim == 3:
        # Multi-class: use the predicted class's contributions
        pred_class = int(model.predict(instance)[0])
        values = values[0, :, pred_class]
    else:
        values = values[0]

    df = pd.DataFrame(
        {
            "feature": feature_names,
            "value": instance.iloc[0].values,
            "shap_contribution": values,
        }
    )
    df["abs_contribution"] = df["shap_contribution"].abs()
    df = df.sort_values("abs_contribution", ascending=False).drop(
        columns="abs_contribution"
    )
    return df.reset_index(drop=True)
