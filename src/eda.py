"""
eda.py
------
Exploratory Data Analysis utilities: summary statistics, correlation
analysis, distribution and boxplot chart generation, value counts,
and automatic top-insight extraction.
"""

import pandas as pd
import numpy as np

try:
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    px = None
    HAS_PLOTLY = False

from src.utils import get_logger

LOGGER = get_logger(__name__)


def get_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute descriptive summary statistics for all numeric columns.

    Args:
        df: Input DataFrame.

    Returns:
        DataFrame of summary statistics (count, mean, std, min, max, etc.)
    """
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.empty:
        return pd.DataFrame()
    return numeric_df.describe().T.round(3)


def get_correlation_heatmap(df: pd.DataFrame):
    """
    Build a Plotly correlation heatmap for numeric columns.

    Args:
        df: Input DataFrame.

    Returns:
        Plotly Figure object (or JSON-ready dict when plotly is not installed),
        or None if fewer than 2 numeric columns exist.
    """
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] < 2:
        return None

    corr = numeric_df.corr().round(2)
    if HAS_PLOTLY:
        fig = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            title="Correlation Heatmap",
            aspect="auto",
        )
        fig.update_layout(height=500)
        return fig

    cols = corr.columns.tolist()
    return {
        "data": [
            {
                "type": "heatmap",
                "z": corr.values.tolist(),
                "x": cols,
                "y": cols,
                "colorscale": "RdBu",
                "reversescale": True,
                "zmin": -1,
                "zmax": 1,
                "text": corr.values.tolist(),
                "texttemplate": "%{text}",
            }
        ],
        "layout": {"title": {"text": "Correlation Heatmap"}, "height": 500},
    }


def get_distribution_chart(df: pd.DataFrame, column: str):
    """
    Build a histogram showing the distribution of a numeric column.

    Args:
        df: Input DataFrame.
        column: Column name to plot.

    Returns:
        Plotly Figure object or JSON-ready dict.
    """
    if HAS_PLOTLY:
        fig = px.histogram(
            df, x=column, nbins=40, title=f"Distribution of {column}", marginal="box"
        )
        fig.update_layout(height=400)
        return fig

    values = df[column].dropna().tolist()
    return {
        "data": [{"type": "histogram", "x": values, "nbinsx": 40, "name": column}],
        "layout": {
            "title": {"text": f"Distribution of {column}"},
            "xaxis": {"title": column},
            "yaxis": {"title": "count"},
            "height": 400,
        },
    }


def get_boxplot(df: pd.DataFrame, column: str, group_by: str = None):
    """
    Build a boxplot for a numeric column, optionally grouped by a
    categorical column.

    Args:
        df: Input DataFrame.
        column: Numeric column to plot.
        group_by: Optional categorical column to group by.

    Returns:
        Plotly Figure object or JSON-ready dict.
    """
    if HAS_PLOTLY:
        if group_by and group_by in df.columns:
            fig = px.box(df, x=group_by, y=column, title=f"{column} by {group_by}")
        else:
            fig = px.box(df, y=column, title=f"Boxplot of {column}")
        fig.update_layout(height=400)
        return fig

    if group_by and group_by in df.columns:
        valid = df[[group_by, column]].dropna()
        return {
            "data": [
                {
                    "type": "box",
                    "x": valid[group_by].astype(str).tolist(),
                    "y": valid[column].tolist(),
                    "name": column,
                }
            ],
            "layout": {
                "title": {"text": f"{column} by {group_by}"},
                "xaxis": {"title": group_by},
                "yaxis": {"title": column},
                "height": 400,
            },
        }
    return {
        "data": [{"type": "box", "y": df[column].dropna().tolist(), "name": column}],
        "layout": {
            "title": {"text": f"Boxplot of {column}"},
            "yaxis": {"title": column},
            "height": 400,
        },
    }


def get_value_counts(df: pd.DataFrame, column: str, top_n: int = 15) -> pd.DataFrame:
    """
    Compute top value counts for a categorical column.

    Args:
        df: Input DataFrame.
        column: Column to analyze.
        top_n: Number of top categories to return.

    Returns:
        DataFrame with value and count columns.
    """
    counts = df[column].value_counts().head(top_n).reset_index()
    counts.columns = [column, "count"]
    return counts


def get_value_counts_chart(df: pd.DataFrame, column: str, top_n: int = 15):
    """
    Build a bar chart of the most frequent categories in a column.

    Args:
        df: Input DataFrame.
        column: Categorical column to plot.
        top_n: Number of top categories to display.

    Returns:
        Plotly Figure object or JSON-ready dict.
    """
    counts = get_value_counts(df, column, top_n)
    if HAS_PLOTLY:
        fig = px.bar(
            counts, x=column, y="count", title=f"Top {top_n} categories in {column}"
        )
        fig.update_layout(height=400)
        return fig

    return {
        "data": [
            {
                "type": "bar",
                "x": counts[column].astype(str).tolist(),
                "y": counts["count"].tolist(),
            }
        ],
        "layout": {
            "title": {"text": f"Top {top_n} categories in {column}"},
            "xaxis": {"title": column},
            "yaxis": {"title": "count"},
            "height": 400,
        },
    }


def generate_top_insights(df: pd.DataFrame, max_insights: int = 8) -> list:
    """
    Automatically generate a list of plain-English insights about the
    dataset based on simple statistical heuristics (high correlation,
    skewness, dominant categories, missing data, etc.).

    Args:
        df: Input DataFrame.
        max_insights: Maximum number of insights to return.

    Returns:
        List of insight strings.
    """
    insights = []
    numeric_df = df.select_dtypes(include="number")
    categorical_df = df.select_dtypes(include=["object", "category", "bool"])

    # Dataset size
    insights.append(
        f"The dataset contains {df.shape[0]:,} rows and {df.shape[1]} columns."
    )

    # Missing data
    missing_pct = (df.isnull().sum().sum() / df.size) * 100 if df.size else 0
    if missing_pct > 0:
        insights.append(f"Approximately {missing_pct:.1f}% of all cells are missing.")

    # Strong correlations
    if numeric_df.shape[1] >= 2:
        corr = numeric_df.corr().abs()
        corr_values = corr.values.copy()
        np.fill_diagonal(corr_values, 0)
        corr = pd.DataFrame(corr_values, index=corr.index, columns=corr.columns)
        max_corr = corr.unstack().sort_values(ascending=False)
        seen = set()
        for (col1, col2), value in max_corr.items():
            if col1 == col2 or (col2, col1) in seen:
                continue
            seen.add((col1, col2))
            if value > 0.7:
                insights.append(
                    f"'{col1}' and '{col2}' are strongly correlated (r={value:.2f})."
                )
            if len(seen) >= 3:
                break

    # Skewed numeric columns
    for col in numeric_df.columns:
        skew = numeric_df[col].skew()
        if abs(skew) > 1.5:
            direction = "right" if skew > 0 else "left"
            insights.append(f"'{col}' is heavily {direction}-skewed (skew={skew:.2f}).")

    # Dominant categories
    for col in categorical_df.columns:
        counts = df[col].value_counts(normalize=True)
        if not counts.empty and counts.iloc[0] > 0.6:
            insights.append(
                f"'{counts.index[0]}' dominates the '{col}' column "
                f"({counts.iloc[0] * 100:.1f}% of records)."
            )

    # Outlier-heavy columns
    for col in numeric_df.columns:
        q1, q3 = numeric_df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outlier_pct = (
            (numeric_df[col] < lower) | (numeric_df[col] > upper)
        ).mean() * 100
        if outlier_pct > 5:
            insights.append(f"'{col}' contains a notable share of outliers "
                             f"({outlier_pct:.1f}% of values).")

    return insights[:max_insights]
