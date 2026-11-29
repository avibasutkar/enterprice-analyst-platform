"""
report_generator.py
---------------------
Generates a downloadable PDF report summarizing dataset insights,
model performance, and the best model, using the fpdf2 library.
Also provides helpers to export the cleaned dataset and model
results as CSV files.
"""

import os
from datetime import datetime

import pandas as pd
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from src.utils import get_logger, ensure_dir, get_writable_path

LOGGER = get_logger(__name__)


def _latin1_safe(text) -> str:
    """Convert text cleanly for FPDF built-in Latin-1 fonts."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


class PDFReport(FPDF):
    """Custom FPDF subclass with a branded header and footer."""

    def header(self):
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 30, 90)
        self.cell(0, 10, "Enterprise Predictive Analytics Platform", ln=True, align="C")
        self.set_font("Helvetica", "", 10)
        self.set_text_color(100, 100, 100)
        self.cell(0, 6, "Automated Data & Model Report", ln=True, align="C")
        self.ln(4)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")


def _add_section_title(pdf: PDFReport, title: str) -> None:
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(20, 20, 20)
    pdf.ln(4)
    pdf.cell(0, 8, title, ln=True)
    pdf.set_draw_color(200, 200, 200)
    pdf.line(pdf.get_x(), pdf.get_y(), pdf.get_x() + 190, pdf.get_y())
    pdf.ln(2)


def _add_bullet_list(pdf: PDFReport, items: list) -> None:
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(40, 40, 40)
    for item in items:
        pdf.multi_cell(
            0, 6, f"-  {_latin1_safe(item)}", new_x=XPos.LMARGIN, new_y=YPos.NEXT
        )
    pdf.ln(1)


def generate_pdf_report(
    dataset_info: dict,
    insights: dict,
    results_df: pd.DataFrame,
    best_model_name: str,
    task_type: str,
    output_path: str = None,
) -> str:
    """
    Build a complete PDF report covering dataset overview, AI insights,
    model comparison, and the recommended best model.

    Args:
        dataset_info: Output of data_loader.get_dataset_info.
        insights: Output of insights.generate_full_report_insights.
        results_df: Model evaluation comparison DataFrame.
        best_model_name: Name of the best-performing model.
        task_type: "classification" or "regression".
        output_path: Where to save the generated PDF.

    Returns:
        Path to the saved PDF file.
    """
    target_path = output_path or get_writable_path("reports", "analytics_report.pdf")
    ensure_dir(os.path.dirname(target_path))

    pdf = PDFReport()
    pdf.add_page()

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 6, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.ln(2)

    # --- Dataset Overview ---
    _add_section_title(pdf, "1. Dataset Overview")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, f"Rows: {dataset_info.get('n_rows')}", ln=True)
    pdf.cell(0, 6, f"Columns: {dataset_info.get('n_columns')}", ln=True)
    pdf.cell(0, 6, f"Numeric columns: {len(dataset_info.get('numeric_columns', []))}", ln=True)
    pdf.cell(0, 6, f"Categorical columns: {len(dataset_info.get('categorical_columns', []))}", ln=True)
    pdf.cell(0, 6, _latin1_safe(f"Memory usage: {dataset_info.get('memory_usage')}"), ln=True)

    # --- Dataset Insights ---
    _add_section_title(pdf, "2. AI-Generated Dataset Insights")
    _add_bullet_list(pdf, insights.get("dataset_insights", []))

    # --- Model Comparison ---
    _add_section_title(pdf, "3. Model Comparison")
    if not results_df.empty:
        pdf.set_font("Helvetica", "B", 9)
        col_width = 190 / (len(results_df.columns) + 1)
        pdf.cell(col_width, 7, "Model", border=1)
        for col in results_df.columns:
            pdf.cell(col_width, 7, _latin1_safe(col)[:16], border=1)
        pdf.ln()

        pdf.set_font("Helvetica", "", 9)
        for model_name, row in results_df.iterrows():
            label = model_name if model_name != best_model_name else f"* {model_name}"
            pdf.cell(col_width, 7, _latin1_safe(label)[:22], border=1)
            for val in row:
                pdf.cell(col_width, 7, _latin1_safe(val)[:14], border=1)
            pdf.ln()
        pdf.ln(2)
        pdf.set_font("Helvetica", "I", 8)
        pdf.cell(0, 5, "* indicates the best performing model", ln=True)
    else:
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, "No model results available.", ln=True)

    # --- Best Model & Recommendations ---
    _add_section_title(pdf, "4. Best Model & Recommendations")
    pdf.set_font("Helvetica", "", 10)
    pdf.multi_cell(
        0,
        6,
        _latin1_safe(f"Recommended model: {best_model_name} ({task_type})"),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(1)
    _add_bullet_list(pdf, insights.get("model_insights", []))

    # --- Risks & Opportunities ---
    _add_section_title(pdf, "5. Risks & Opportunities")
    risk_items = insights.get("risk_opportunity_insights", [])
    if risk_items:
        _add_bullet_list(pdf, risk_items)
    else:
        pdf.set_font("Helvetica", "", 10)
        pdf.cell(0, 6, "No significant risks detected.", ln=True)

    pdf.output(target_path)
    LOGGER.info(f"PDF report saved to {target_path}")
    return target_path


def export_cleaned_dataset(df: pd.DataFrame, output_path: str = None) -> str:
    """Export the cleaned/processed dataset to a CSV file."""
    target_path = output_path or get_writable_path(
        "data", "processed", "cleaned_dataset.csv"
    )
    ensure_dir(os.path.dirname(target_path))
    df.to_csv(target_path, index=False)
    LOGGER.info(f"Cleaned dataset exported to {target_path}")
    return target_path


def export_model_results(results_df: pd.DataFrame, output_path: str = None) -> str:
    """Export the model comparison table to a CSV file."""
    target_path = output_path or get_writable_path("reports", "model_results.csv")
    ensure_dir(os.path.dirname(target_path))
    results_df.to_csv(target_path)
    LOGGER.info(f"Model results exported to {target_path}")
    return target_path
