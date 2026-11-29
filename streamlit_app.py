"""
app.py
------
Main Streamlit application for the Enterprise Predictive Analytics
Platform. Ties together data loading, validation, preprocessing, EDA,
model training, evaluation, explainability, AI insights, a chat
interface, report generation, and history — across 10 tabs.
"""

import os
import sys

import streamlit as st
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src import data_loader, data_validator, preprocessing, eda
from src import model_trainer, evaluation, explainability, insights
from src import chatbot, report_generator, database
from src.utils import get_logger

LOGGER = get_logger(__name__)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Enterprise Predictive Analytics Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

database.init_db()

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
defaults = {
    "df": None,
    "file_name": None,
    "dataset_id": None,
    "target_column": None,
    "preprocessor": None,
    "X_train": None,
    "X_test": None,
    "y_train": None,
    "y_test": None,
    "task_type": None,
    "fitted_models": None,
    "results_df": None,
    "best_model_name": None,
    "chat_history": [],
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📊 EPAP")
    st.caption("Enterprise Predictive Analytics Platform")
    st.markdown("---")
    if st.session_state.df is not None:
        st.success(f"Dataset loaded: **{st.session_state.file_name}**")
        st.write(f"Rows: {st.session_state.df.shape[0]:,}")
        st.write(f"Columns: {st.session_state.df.shape[1]}")
        if st.session_state.task_type:
            st.write(f"Task: **{st.session_state.task_type}**")
        if st.session_state.best_model_name:
            st.write(f"Best model: **{st.session_state.best_model_name}**")
    else:
        st.info("Upload a dataset to get started.")
    st.markdown("---")
    st.caption("Built with Streamlit, Scikit-learn, XGBoost, LightGBM, CatBoost & SHAP")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_names = [
    "1. Upload Dataset",
    "2. Data Validation",
    "3. EDA",
    "4. Model Training",
    "5. Evaluation",
    "6. Explainability",
    "7. AI Insights",
    "8. Chat with Data",
    "9. Reports",
    "10. History",
]
tabs = st.tabs(tab_names)

# ===========================================================================
# TAB 1: UPLOAD DATASET
# ===========================================================================
with tabs[0]:
    st.header("📁 Upload Dataset")
    st.write("Upload a CSV or Excel file to begin your analysis.")

    uploaded_file = st.file_uploader("Choose a file", type=["csv", "xlsx", "xls"])

    if uploaded_file is not None:
        try:
            df = data_loader.load_dataset(uploaded_file)
            st.session_state.df = df
            st.session_state.file_name = uploaded_file.name

            raw_path = data_loader.save_raw_copy(df, uploaded_file.name)
            info = data_loader.get_dataset_info(df)

            dataset_id = database.insert_dataset(
                uploaded_file.name, info["n_rows"], info["n_columns"]
            )
            st.session_state.dataset_id = dataset_id

            st.success(f"Dataset loaded successfully! Saved a raw copy to `{raw_path}`.")

            col1, col2, col3 = st.columns(3)
            col1.metric("Rows", f"{info['n_rows']:,}")
            col2.metric("Columns", info["n_columns"])
            col3.metric("Memory Usage", info["memory_usage"])

            st.subheader("Dataset Preview")
            st.dataframe(df.head(20), use_container_width=True)

            st.subheader("Column Data Types")
            dtype_df = pd.DataFrame(
                {"Column": info["columns"], "Data Type": [info["dtypes"][c] for c in info["columns"]]}
            )
            st.dataframe(dtype_df, use_container_width=True)

        except data_loader.DataLoaderError as e:
            st.error(str(e))
    elif st.session_state.df is not None:
        st.info("Using previously uploaded dataset. Upload a new file to replace it.")
        st.dataframe(st.session_state.df.head(20), use_container_width=True)

# ===========================================================================
# TAB 2: DATA VALIDATION
# ===========================================================================
with tabs[1]:
    st.header("🔍 Data Validation")

    if st.session_state.df is None:
        st.warning("Please upload a dataset first in the 'Upload Dataset' tab.")
    else:
        df = st.session_state.df
        validation = data_validator.run_full_validation(df)

        st.subheader("Missing Values")
        st.dataframe(validation["missing_values"], use_container_width=True)

        st.subheader("Duplicate Rows")
        dup_info = validation["duplicates"]
        col1, col2 = st.columns(2)
        col1.metric("Duplicate Rows", dup_info["n_duplicates"])
        col2.metric("Percent Duplicates", f"{dup_info['percent_duplicates']}%")
        if dup_info["n_duplicates"] > 0:
            with st.expander("View duplicate rows"):
                st.dataframe(dup_info["duplicate_rows"], use_container_width=True)

        st.subheader("Outlier Detection (IQR Method)")
        st.dataframe(validation["outliers"], use_container_width=True)

        st.subheader("Data Type & Cardinality Summary")
        st.dataframe(validation["dtype_summary"], use_container_width=True)

        st.subheader("🎯 Target Column Selection")
        target_column = st.selectbox(
            "Select the target column for modeling",
            options=df.columns.tolist(),
            index=len(df.columns) - 1,
            key="target_select",
        )

        if st.button("Validate Target Column"):
            result = data_validator.validate_target_column(df, target_column)
            if result["valid"]:
                st.success(result["message"])
                st.session_state.target_column = target_column
            else:
                st.error(result["message"])

# ===========================================================================
# TAB 3: EDA
# ===========================================================================
with tabs[2]:
    st.header("📈 Exploratory Data Analysis")

    if st.session_state.df is None:
        st.warning("Please upload a dataset first in the 'Upload Dataset' tab.")
    else:
        df = st.session_state.df

        st.subheader("Summary Statistics")
        st.dataframe(eda.get_summary_statistics(df), use_container_width=True)

        st.subheader("Correlation Heatmap")
        corr_fig = eda.get_correlation_heatmap(df)
        if corr_fig:
            st.plotly_chart(corr_fig, use_container_width=True)
        else:
            st.info("Need at least 2 numeric columns to show a correlation heatmap.")

        numeric_cols = df.select_dtypes(include="number").columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

        if numeric_cols:
            st.subheader("Distribution Chart")
            dist_col = st.selectbox("Select numeric column", numeric_cols, key="dist_col")
            st.plotly_chart(eda.get_distribution_chart(df, dist_col), use_container_width=True)

            st.subheader("Boxplot")
            box_col = st.selectbox("Select numeric column for boxplot", numeric_cols, key="box_col")
            group_col = st.selectbox(
                "Group by (optional)", ["None"] + categorical_cols, key="group_col"
            )
            group_by = None if group_col == "None" else group_col
            st.plotly_chart(eda.get_boxplot(df, box_col, group_by), use_container_width=True)

        if categorical_cols:
            st.subheader("Value Counts")
            cat_col = st.selectbox("Select categorical column", categorical_cols, key="cat_col")
            st.plotly_chart(eda.get_value_counts_chart(df, cat_col), use_container_width=True)

        st.subheader("🧠 Top Auto-Generated Insights")
        for insight in eda.generate_top_insights(df):
            st.markdown(f"- {insight}")

# ===========================================================================
# TAB 4: MODEL TRAINING
# ===========================================================================
with tabs[3]:
    st.header("🤖 Model Training")

    if st.session_state.df is None:
        st.warning("Please upload a dataset first in the 'Upload Dataset' tab.")
    elif not st.session_state.target_column:
        st.warning("Please select and validate a target column in the 'Data Validation' tab.")
    else:
        df = st.session_state.df
        target_column = st.session_state.target_column
        st.write(f"Target column: **{target_column}**")

        test_size = st.slider("Test set size", 0.1, 0.4, 0.2, 0.05)

        if st.button("🚀 Run Preprocessing & Train All Models", type="primary"):
            with st.spinner("Preprocessing data..."):
                preprocessor = preprocessing.Preprocessor()
                X_train, X_test, y_train, y_test = preprocessor.fit_transform(
                    df, target_column, test_size=test_size
                )
                st.session_state.preprocessor = preprocessor
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                st.session_state.task_type = preprocessor.task_type

            st.success(f"Preprocessing complete. Detected task: **{preprocessor.task_type}**")

            progress_bar = st.progress(0, text="Starting model training...")

            def _update_progress(name, idx, total):
                progress_bar.progress(idx / total, text=f"Trained {name} ({idx}/{total})")

            with st.spinner("Training models..."):
                fitted_models = model_trainer.train_all_models(
                    X_train, y_train, preprocessor.task_type, progress_callback=_update_progress
                )
                st.session_state.fitted_models = fitted_models

            results_df = evaluation.evaluate_all_models(
                fitted_models, X_test, y_test, preprocessor.task_type
            )
            best_model_name = evaluation.get_best_model_name(results_df, preprocessor.task_type)

            st.session_state.results_df = results_df
            st.session_state.best_model_name = best_model_name

            if st.session_state.dataset_id:
                database.insert_model_results(
                    st.session_state.dataset_id, results_df, preprocessor.task_type, best_model_name
                )

            st.success(f"✅ Training complete! Best model: **{best_model_name}**")
            st.dataframe(results_df, use_container_width=True)

        if st.session_state.fitted_models:
            st.info(
                f"{len(st.session_state.fitted_models)} models trained. "
                "See the 'Evaluation' tab for full metrics."
            )

# ===========================================================================
# TAB 5: EVALUATION
# ===========================================================================
with tabs[4]:
    st.header("📊 Model Evaluation")

    if st.session_state.results_df is None:
        st.warning("Please train models first in the 'Model Training' tab.")
    else:
        results_df = st.session_state.results_df
        best_model_name = st.session_state.best_model_name
        task_type = st.session_state.task_type

        st.subheader("Model Comparison Table")
        st.dataframe(
            results_df.style.highlight_max(
                axis=0, subset=[c for c in results_df.columns if c not in ("MAE", "MSE", "RMSE")]
            ),
            use_container_width=True,
        )

        st.success(f"🏆 Best Model: **{best_model_name}**")

        if task_type == "classification":
            st.subheader("Confusion Matrix")
            selected_model = st.selectbox(
                "Select model for confusion matrix", list(st.session_state.fitted_models.keys()),
                index=list(st.session_state.fitted_models.keys()).index(best_model_name),
            )
            model = st.session_state.fitted_models[selected_model]
            cm_fig = evaluation.get_confusion_matrix_chart(
                model, st.session_state.X_test, st.session_state.y_test
            )
            st.plotly_chart(cm_fig, use_container_width=True)

        st.subheader("Metric Comparison Chart")
        primary_metric = "F1 Score" if task_type == "classification" else "R2 Score"
        if primary_metric in results_df.columns:
            st.bar_chart(results_df[primary_metric])

# ===========================================================================
# TAB 6: EXPLAINABILITY
# ===========================================================================
with tabs[5]:
    st.header("🔬 Explainable AI")

    if st.session_state.fitted_models is None:
        st.warning("Please train models first in the 'Model Training' tab.")
    else:
        model_names = list(st.session_state.fitted_models.keys())
        selected_model_name = st.selectbox(
            "Select a model to explain",
            model_names,
            index=model_names.index(st.session_state.best_model_name),
        )
        model = st.session_state.fitted_models[selected_model_name]
        feature_names = st.session_state.X_train.columns.tolist()

        st.subheader("Native Feature Importance")
        importance_df = explainability.get_feature_importance(model, feature_names)
        if not importance_df.empty:
            st.dataframe(importance_df, use_container_width=True)
            chart = explainability.get_feature_importance_chart(importance_df)
            st.plotly_chart(chart, use_container_width=True)
        else:
            st.info("This model does not expose native feature importance.")

        st.subheader("SHAP Explanation")
        sample_size = min(100, len(st.session_state.X_test))
        if st.button("Compute SHAP Values (uses a sample for speed)"):
            with st.spinner("Computing SHAP values..."):
                X_sample = st.session_state.X_test.sample(
                    sample_size, random_state=42
                ) if len(st.session_state.X_test) > sample_size else st.session_state.X_test
                try:
                    shap_values = explainability.compute_shap_values(model, X_sample)
                    shap_chart = explainability.get_shap_summary_chart(shap_values, X_sample)
                    st.plotly_chart(shap_chart, use_container_width=True)
                except Exception as e:
                    st.error(f"SHAP computation failed for this model type: {e}")

        st.subheader("Explain a Single Prediction")
        row_idx = st.number_input(
            "Test set row index to explain", min_value=0,
            max_value=len(st.session_state.X_test) - 1, value=0,
        )
        if st.button("Explain This Prediction"):
            instance = st.session_state.X_test.iloc[[row_idx]]
            try:
                explanation_df = explainability.explain_single_prediction(
                    model, instance, feature_names
                )
                st.dataframe(explanation_df, use_container_width=True)
            except Exception as e:
                st.error(f"Could not generate explanation: {e}")

# ===========================================================================
# TAB 7: AI INSIGHTS
# ===========================================================================
with tabs[6]:
    st.header("🧠 AI Insights")

    if st.session_state.df is None:
        st.warning("Please upload a dataset first in the 'Upload Dataset' tab.")
    else:
        df = st.session_state.df

        if st.session_state.results_df is not None:
            full_insights = insights.generate_full_report_insights(
                df,
                st.session_state.target_column,
                st.session_state.task_type,
                st.session_state.results_df,
                st.session_state.best_model_name,
            )
        else:
            full_insights = {
                "dataset_insights": insights.generate_dataset_insights(df),
                "model_insights": ["Train models in the 'Model Training' tab to see model insights."],
                "risk_opportunity_insights": [],
            }

        st.subheader("📊 Dataset Insights")
        for item in full_insights["dataset_insights"]:
            st.markdown(f"- {item}")

        st.subheader("🤖 Model Insights")
        for item in full_insights["model_insights"]:
            st.markdown(f"- {item}")

        st.subheader("⚠️ Risks & Opportunities")
        if full_insights["risk_opportunity_insights"]:
            for item in full_insights["risk_opportunity_insights"]:
                st.markdown(f"- {item}")
        else:
            st.info("Select a target column and train models to see risk/opportunity insights.")

        st.session_state["_last_insights"] = full_insights

# ===========================================================================
# TAB 8: CHAT WITH DATA
# ===========================================================================
with tabs[7]:
    st.header("💬 Chat with Your Data")

    if st.session_state.df is None:
        st.warning("Please upload a dataset first in the 'Upload Dataset' tab.")
    else:
        df = st.session_state.df
        bot = chatbot.DataChatbot(df)

        for role, message in st.session_state.chat_history:
            with st.chat_message(role):
                st.markdown(message)

        user_question = st.chat_input("Ask a question about your dataset...")
        if user_question:
            st.session_state.chat_history.append(("user", user_question))
            answer = bot.answer(user_question)
            st.session_state.chat_history.append(("assistant", answer))
            st.rerun()

        st.caption(
            "Try: 'How many missing values are there?', 'What is the average of [column]?', "
            "'What is the most common value in [column]?'"
        )

# ===========================================================================
# TAB 9: REPORTS
# ===========================================================================
with tabs[8]:
    st.header("📄 Reports & Downloads")

    if st.session_state.df is None:
        st.warning("Please upload a dataset first in the 'Upload Dataset' tab.")
    else:
        df = st.session_state.df

        st.subheader("Download Cleaned Dataset")
        if st.session_state.X_train is not None:
            cleaned_path = report_generator.export_cleaned_dataset(df)
            with open(cleaned_path, "rb") as f:
                st.download_button(
                    "⬇️ Download Cleaned Dataset (CSV)", f, file_name="cleaned_dataset.csv"
                )
        else:
            st.info("Run preprocessing in 'Model Training' tab first to export the cleaned dataset.")

        st.subheader("Download Model Results")
        if st.session_state.results_df is not None:
            results_path = report_generator.export_model_results(st.session_state.results_df)
            with open(results_path, "rb") as f:
                st.download_button(
                    "⬇️ Download Model Results (CSV)", f, file_name="model_results.csv"
                )
        else:
            st.info("Train models first to export model results.")

        st.subheader("Download Full PDF Report")
        if st.session_state.results_df is not None:
            if st.button("📄 Generate PDF Report"):
                with st.spinner("Generating PDF report..."):
                    dataset_info = data_loader.get_dataset_info(df)
                    full_insights = st.session_state.get("_last_insights") or insights.generate_full_report_insights(
                        df,
                        st.session_state.target_column,
                        st.session_state.task_type,
                        st.session_state.results_df,
                        st.session_state.best_model_name,
                    )
                    pdf_path = report_generator.generate_pdf_report(
                        dataset_info,
                        full_insights,
                        st.session_state.results_df,
                        st.session_state.best_model_name,
                        st.session_state.task_type,
                    )
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        "⬇️ Download PDF Report", f, file_name="analytics_report.pdf"
                    )
        else:
            st.info("Train models first to generate the full PDF report.")

# ===========================================================================
# TAB 10: HISTORY
# ===========================================================================
with tabs[9]:
    st.header("🕒 History")

    st.subheader("Uploaded Datasets")
    datasets = database.get_all_datasets()
    if datasets:
        st.dataframe(pd.DataFrame(datasets), use_container_width=True)
    else:
        st.info("No datasets uploaded yet.")

    st.subheader("Model Training History")
    if datasets:
        dataset_options = {f"{d['file_name']} (id={d['id']})": d["id"] for d in datasets}
        selected_label = st.selectbox("Select a dataset", list(dataset_options.keys()))
        selected_id = dataset_options[selected_label]
        model_history = database.get_model_results_for_dataset(selected_id)
        if model_history:
            st.dataframe(pd.DataFrame(model_history), use_container_width=True)
        else:
            st.info("No model results recorded for this dataset yet.")

    st.subheader("Full Action Log")
    history_log = database.get_full_history()
    if history_log:
        st.dataframe(pd.DataFrame(history_log), use_container_width=True)
    else:
        st.info("No history recorded yet.")
