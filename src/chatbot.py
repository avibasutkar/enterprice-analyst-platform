"""
chatbot.py
----------
A rule-based "chat with your data" engine. Parses natural-language
questions about the uploaded dataset and answers using computed
statistics, without requiring any external LLM API.
"""

import re
import pandas as pd
import numpy as np

from src.utils import get_logger

LOGGER = get_logger(__name__)


class DataChatbot:
    """
    Lightweight rule-based chatbot that answers questions about a
    pandas DataFrame using pattern matching and descriptive statistics.
    """

    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.columns_lower = {c.lower(): c for c in df.columns}

    # ------------------------------------------------------------------
    def _find_column(self, text: str):
        """Find the first dataset column mentioned in the question text."""
        text_lower = text.lower()
        for col_lower, col_original in self.columns_lower.items():
            if col_lower in text_lower:
                return col_original
        return None

    # ------------------------------------------------------------------
    def answer(self, question: str) -> str:
        """
        Generate an answer to a natural-language question about the
        dataset.

        Args:
            question: User's question string.

        Returns:
            A plain-English answer string.
        """
        q = question.lower().strip()

        try:
            if any(k in q for k in ["how many rows", "number of rows", "rows are there"]):
                return f"The dataset has **{self.df.shape[0]:,} rows**."

            if any(k in q for k in ["how many columns", "number of columns"]):
                return f"The dataset has **{self.df.shape[1]} columns**."

            if "columns" in q and "list" in q or q.strip() in ("columns", "what are the columns"):
                return "The columns are: " + ", ".join(self.df.columns)

            if "missing" in q or "null" in q:
                return self._answer_missing(q)

            if "duplicate" in q:
                n_dup = self.df.duplicated().sum()
                return f"There are **{n_dup} duplicate rows** in the dataset."

            if any(k in q for k in ["average", "mean"]):
                return self._answer_aggregate(q, "mean")

            if any(k in q for k in ["median"]):
                return self._answer_aggregate(q, "median")

            if any(k in q for k in ["maximum", "max", "highest"]):
                return self._answer_aggregate(q, "max")

            if any(k in q for k in ["minimum", "min", "lowest"]):
                return self._answer_aggregate(q, "min")

            if any(k in q for k in ["sum", "total"]):
                return self._answer_aggregate(q, "sum")

            if any(k in q for k in ["unique", "distinct"]):
                return self._answer_unique(q)

            if any(k in q for k in ["correlat"]):
                return self._answer_correlation(q)

            if any(k in q for k in ["most common", "most frequent", "top category", "mode"]):
                return self._answer_mode(q)

            if any(k in q for k in ["data type", "dtype"]):
                return self._answer_dtype(q)

            return (
                "I couldn't quite understand that question. Try asking things like "
                "'What is the average of [column]?', 'How many missing values are "
                "there?', or 'What is the most common value in [column]?'."
            )

        except Exception as exc:
            LOGGER.exception("Chatbot failed to answer question")
            return f"Sorry, I ran into an error trying to answer that: {exc}"

    # ------------------------------------------------------------------
    def _answer_missing(self, q: str) -> str:
        col = self._find_column(q)
        if col:
            n_missing = self.df[col].isnull().sum()
            return f"Column **{col}** has **{n_missing}** missing values."
        total_missing = self.df.isnull().sum().sum()
        return f"The dataset has **{total_missing}** missing values in total."

    def _answer_aggregate(self, q: str, func: str) -> str:
        col = self._find_column(q)
        if not col:
            return "Please mention a specific column name in your question."
        if not pd.api.types.is_numeric_dtype(self.df[col]):
            return f"Column '{col}' is not numeric, so I can't compute a {func} for it."
        value = getattr(self.df[col], func)()
        return f"The {func} of **{col}** is **{value:,.3f}**."

    def _answer_unique(self, q: str) -> str:
        col = self._find_column(q)
        if not col:
            return "Please mention a specific column name in your question."
        n_unique = self.df[col].nunique()
        return f"Column **{col}** has **{n_unique}** unique values."

    def _answer_correlation(self, q: str) -> str:
        numeric_df = self.df.select_dtypes(include="number")
        cols_mentioned = [
            self.columns_lower[c] for c in self.columns_lower if c in q
        ]
        if len(cols_mentioned) >= 2:
            c1, c2 = cols_mentioned[0], cols_mentioned[1]
            corr = self.df[[c1, c2]].corr().iloc[0, 1]
            return f"The correlation between **{c1}** and **{c2}** is **{corr:.3f}**."
        if numeric_df.shape[1] < 2:
            return "There aren't enough numeric columns to compute correlations."
        corr = numeric_df.corr().abs()
        corr_values = corr.values.copy()
        np.fill_diagonal(corr_values, 0)
        corr = pd.DataFrame(corr_values, index=corr.index, columns=corr.columns)
        max_pair = corr.unstack().idxmax()
        max_val = corr.unstack().max()
        return (
            f"The strongest correlation overall is between **{max_pair[0]}** and "
            f"**{max_pair[1]}** (r={max_val:.3f}). Mention two specific column "
            "names for a direct comparison."
        )

    def _answer_mode(self, q: str) -> str:
        col = self._find_column(q)
        if not col:
            return "Please mention a specific column name in your question."
        mode_val = self.df[col].mode()
        if mode_val.empty:
            return f"Column '{col}' has no mode (likely all missing values)."
        return f"The most common value in **{col}** is **{mode_val.iloc[0]}**."

    def _answer_dtype(self, q: str) -> str:
        col = self._find_column(q)
        if col:
            return f"Column **{col}** has data type **{self.df[col].dtype}**."
        dtypes_str = ", ".join(f"{c}: {t}" for c, t in self.df.dtypes.astype(str).items())
        return f"Column data types: {dtypes_str}"
