"""
insights.py
------------
Generates plain-English AI insights covering dataset trends, model
performance, risks, and opportunities. Combines outputs from the EDA
and evaluation modules into a narrative summary, with no dependency
on external LLM APIs (fully rule-based and deterministic).
"""

import pandas as pd
import numpy as np

from src.eda import generate_top_insights
from src.utils import get_logger

LOGGER = get_logger(__name__)


def generate_dataset_insights(df: pd.DataFrame) -> list:
    """
    Generate dataset-level insights (wraps eda.generate_top_insights
    for reuse within the broader insights module).

    Args:
        df: Input DataFrame.

    Returns:
        List of insight strings.
    """
    return generate_top_insights(df)


def generate_model_insights(
    results_df: pd.DataFrame, task_type: str, best_model_name: str
) -> list:
    """
    Generate plain-English insights about model performance, comparing
    the best model against the rest and flagging notable patterns.

    Args:
        results_df: DataFrame of model evaluation metrics.
        task_type: "classification" or "regression".
        best_model_name: Name of the best-performing model.

    Returns:
        List of insight strings.
    """
    insights = []

    if results_df.empty:
        return ["No models were successfully trained, so no model insights are available."]

    primary_metric = "F1 Score" if task_type == "classification" else "R2 Score"
    best_score = results_df.loc[best_model_name, primary_metric]

    insights.append(
        f"The best performing model is '{best_model_name}' with a "
        f"{primary_metric} of {best_score:.3f}."
    )

    if task_type == "classification":
        if best_score >= 0.9:
            insights.append("Model performance is excellent and likely production-ready.")
        elif best_score >= 0.75:
            insights.append("Model performance is good but could benefit from further tuning.")
        else:
            insights.append(
                "Model performance is moderate; consider feature engineering or "
                "collecting more data to improve accuracy."
            )
    else:
        if best_score >= 0.8:
            insights.append("The model explains a high proportion of variance in the target.")
        elif best_score >= 0.5:
            insights.append(
                "The model explains a moderate proportion of variance; "
                "additional features may improve fit."
            )
        else:
            insights.append(
                "The model explains a low proportion of variance, suggesting the "
                "current features may not be strongly predictive of the target."
            )

    # Spread between best and worst model
    spread = results_df[primary_metric].max() - results_df[primary_metric].min()
    if spread > 0.15:
        insights.append(
            f"There is a notable performance gap ({spread:.3f}) between the best and "
            "worst models, indicating model choice matters significantly for this dataset."
        )
    else:
        insights.append(
            "All trained models perform similarly, suggesting the dataset's "
            "signal is consistently captured regardless of algorithm choice."
        )

    return insights


def generate_risk_opportunity_insights(
    df: pd.DataFrame, target_column: str, task_type: str
) -> list:
    """
    Generate insights framed as business risks and opportunities based
    on the relationship between features and the target column.

    Args:
        df: Input DataFrame (pre-preprocessing).
        target_column: Name of the target column.
        task_type: "classification" or "regression".

    Returns:
        List of insight strings.
    """
    insights = []
    numeric_df = df.select_dtypes(include="number")

    if target_column not in numeric_df.columns and task_type == "regression":
        return insights

    if task_type == "regression" and target_column in numeric_df.columns:
        corr = numeric_df.corr()[target_column].drop(target_column).abs().sort_values(
            ascending=False
        )
        if not corr.empty:
            top_driver = corr.index[0]
            insights.append(
                f"'{top_driver}' shows the strongest relationship with "
                f"'{target_column}' (|r|={corr.iloc[0]:.2f}) and represents a key "
                "opportunity lever to influence outcomes."
            )

    if task_type == "classification":
        class_balance = df[target_column].value_counts(normalize=True)
        if not class_balance.empty and class_balance.iloc[0] > 0.8:
            insights.append(
                f"The target class '{class_balance.index[0]}' dominates "
                f"({class_balance.iloc[0] * 100:.1f}% of records), indicating a class "
                "imbalance risk that may bias model predictions."
            )

    missing_pct = df.isnull().mean().mean() * 100
    if missing_pct > 10:
        insights.append(
            f"Roughly {missing_pct:.1f}% of the dataset is missing on average, "
            "which is a data quality risk that could affect model reliability."
        )

    return insights


def generate_full_report_insights(
    df: pd.DataFrame,
    target_column: str,
    task_type: str,
    results_df: pd.DataFrame,
    best_model_name: str,
) -> dict:
    """
    Generate the complete bundle of insights used throughout the
    AI Insights tab and the final PDF report.

    Returns:
        Dictionary with keys: dataset_insights, model_insights,
        risk_opportunity_insights.
    """
    return {
        "dataset_insights": generate_dataset_insights(df),
        "model_insights": generate_model_insights(results_df, task_type, best_model_name),
        "risk_opportunity_insights": generate_risk_opportunity_insights(
            df, target_column, task_type
        ),
    }
