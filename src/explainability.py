"""
explainability.py
-------------------
Explainable AI utilities: native feature importance extraction and
SHAP-based explanations for model predictions. Uses `shap` when installed,
and falls back cleanly to native XGBoost/LightGBM TreeSHAP (`pred_contribs`)
or linear/ablation attribution in slim serverless environments.
"""

from types import SimpleNamespace
import numpy as np
import pandas as pd

try:
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    px = None
    HAS_PLOTLY = False

try:
    import shap
    HAS_SHAP = True
except (ImportError, OSError):
    shap = None
    HAS_SHAP = False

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
        Plotly Figure object (or JSON-ready dict), or None if importance_df is empty.
    """
    if importance_df.empty:
        return None

    top_df = importance_df.head(top_n).sort_values("importance")
    title = f"Top {min(top_n, len(top_df))} Feature Importances"
    if HAS_PLOTLY:
        fig = px.bar(
            top_df,
            x="importance",
            y="feature",
            orientation="h",
            title=title,
        )
        fig.update_layout(height=450)
        return fig

    return {
        "data": [
            {
                "type": "bar",
                "x": top_df["importance"].tolist(),
                "y": top_df["feature"].astype(str).tolist(),
                "orientation": "h",
            }
        ],
        "layout": {
            "title": {"text": title},
            "xaxis": {"title": "importance"},
            "yaxis": {"title": "feature"},
            "height": 450,
        },
    }


def _compute_lightweight_attributions(
    model, X_sample: pd.DataFrame, X_background: pd.DataFrame = None
) -> np.ndarray:
    """
    Compute SHAP-compatible attributions without requiring the `shap`/`numba`
    package stack: uses native C++ TreeSHAP for XGBoost/LightGBM, exact linear
    attributions for linear models, and mean-ablation attribution otherwise.
    """
    n_rows, n_cols = X_sample.shape
    bg = X_background if (X_background is not None and not X_background.empty) else X_sample
    mod_name = type(model).__module__

    # 1. Native XGBoost C++ TreeSHAP
    if mod_name.startswith("xgboost"):
        import xgboost as xgb

        contribs = model.get_booster().predict(
            xgb.DMatrix(X_sample), pred_contribs=True
        )
        if contribs.ndim == 3:
            # (n_samples, n_classes, n_features + 1) -> (n_samples, n_features, n_classes)
            return np.transpose(contribs[:, :, :-1], (0, 2, 1))
        return contribs[:, :-1]

    # 2. Native LightGBM C++ TreeSHAP
    if mod_name.startswith("lightgbm"):
        contribs = np.asarray(model.predict(X_sample, pred_contrib=True))
        if contribs.ndim == 2 and contribs.shape[1] == n_cols + 1:
            return contribs[:, :-1]
        if contribs.ndim == 2 and contribs.shape[1] % (n_cols + 1) == 0:
            n_classes = contribs.shape[1] // (n_cols + 1)
            reshaped = contribs.reshape(n_rows, n_classes, n_cols + 1)[:, :, :-1]
            return np.transpose(reshaped, (0, 2, 1))

    # 3. Exact linear attributions
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        baseline = bg.mean(axis=0).to_numpy(dtype=float)
        centered = X_sample.to_numpy(dtype=float) - baseline
        if coef.ndim == 1 or coef.shape[0] == 1:
            w = coef.ravel()
            return centered * w
        # Multiclass linear: (n_samples, n_features, n_classes)
        return centered[:, :, None] * coef.T[None, :, :]

    # 4. Mean-ablation attribution fallback for sklearn trees/ensembles
    baseline_row = bg.mean(axis=0)
    if hasattr(model, "predict_proba"):
        base_preds = model.predict_proba(X_sample)
        if base_preds.shape[1] == 2:
            base_score = base_preds[:, 1]
            eval_fn = lambda df_in: model.predict_proba(df_in)[:, 1]
        else:
            base_score = base_preds
            eval_fn = model.predict_proba
    else:
        base_score = model.predict(X_sample)
        eval_fn = model.predict

    if np.asarray(base_score).ndim == 2:
        n_classes = base_score.shape[1]
        vals = np.zeros((n_rows, n_cols, n_classes), dtype=float)
        for j, col in enumerate(X_sample.columns):
            perturbed = X_sample.copy()
            perturbed[col] = baseline_row[col]
            vals[:, j, :] = base_score - eval_fn(perturbed)
        return vals

    vals = np.zeros((n_rows, n_cols), dtype=float)
    for j, col in enumerate(X_sample.columns):
        perturbed = X_sample.copy()
        perturbed[col] = baseline_row[col]
        vals[:, j] = np.asarray(base_score) - np.asarray(eval_fn(perturbed))
    return vals


def compute_shap_values(model, X_sample: pd.DataFrame, X_background: pd.DataFrame = None):
    """
    Compute SHAP values for a fitted model using the most appropriate
    SHAP explainer available (TreeExplainer for tree models, falling
    back to a generic Explainer or native TreeSHAP/ablation when `shap`
    is not installed).

    Args:
        model: A fitted model.
        X_sample: A (small) sample of feature data to explain. Large
            datasets should be subsampled before calling this function
            for performance reasons.
        X_background: Optional background DataFrame used for single-row
            attributions when `shap` is omitted.

    Returns:
        A shap.Explanation (or SimpleNamespace with `.values`) object.
    """
    if HAS_SHAP:
        try:
            explainer = shap.TreeExplainer(model)
            return explainer(X_sample)
        except Exception:
            LOGGER.info("Falling back to generic SHAP Explainer (non-tree model).")
            explainer = shap.Explainer(model.predict, X_background if X_background is not None else X_sample)
            return explainer(X_sample)

    LOGGER.info("Computing lightweight native/ablation SHAP values (shap package omitted).")
    return SimpleNamespace(
        values=_compute_lightweight_attributions(model, X_sample, X_background=X_background)
    )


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
        Plotly Figure object or JSON-ready dict.
    """
    values = shap_values.values

    # For multi-class classification, average absolute value across classes
    if values.ndim == 3:
        values = np.abs(values).mean(axis=2)

    mean_abs_shap = np.abs(values).mean(axis=0)
    importance_df = pd.DataFrame(
        {"feature": X_sample.columns, "mean_abs_shap": mean_abs_shap}
    ).sort_values("mean_abs_shap", ascending=False).head(max_display)

    sorted_df = importance_df.sort_values("mean_abs_shap")
    if HAS_PLOTLY:
        fig = px.bar(
            sorted_df,
            x="mean_abs_shap",
            y="feature",
            orientation="h",
            title="SHAP Feature Impact (Mean |SHAP value|)",
        )
        fig.update_layout(height=450)
        return fig

    return {
        "data": [
            {
                "type": "bar",
                "x": sorted_df["mean_abs_shap"].tolist(),
                "y": sorted_df["feature"].astype(str).tolist(),
                "orientation": "h",
            }
        ],
        "layout": {
            "title": {"text": "SHAP Feature Impact (Mean |SHAP value|)"},
            "xaxis": {"title": "mean_abs_shap"},
            "yaxis": {"title": "feature"},
            "height": 450,
        },
    }


def explain_single_prediction(
    model,
    instance: pd.DataFrame,
    feature_names: list,
    X_background: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    Generate a human-readable, per-feature SHAP explanation for a
    single prediction instance.

    Args:
        model: Fitted model.
        instance: Single-row DataFrame representing the record to explain.
        feature_names: List of feature names corresponding to instance columns.
        X_background: Optional background dataset for baseline computation.

    Returns:
        DataFrame of feature, value, and shap_contribution, sorted by
        absolute contribution.
    """
    shap_values = compute_shap_values(model, instance, X_background=X_background)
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
