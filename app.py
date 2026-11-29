"""
app.py
------
FastAPI entrypoint and interactive web application wrapper for the
Enterprise Predictive Analytics Platform, optimized for Vercel Python
Functions (Fluid Compute) while preserving all modular `src/` capabilities.
"""

import io
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.sample_data import list_sample_datasets, load_sample_dataframe
from src.session_store import (
    SessionNotFoundError,
    create_session,
    load_session,
    save_session,
)
from src.utils import get_logger, get_writable_path, sanitize_for_json

LOGGER = get_logger(__name__)
ASSETS_DIR = BASE_DIR / "assets"
MAX_UPLOAD_BYTES = 4 * 1024 * 1024  # Stay comfortably under Vercel's 4.5 MB payload cap

app = FastAPI(
    title="Enterprise Predictive Analytics Platform",
    description="FastAPI + Interactive ML Analytics Dashboard deployed on Vercel",
    version="1.0.0",
)

if ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------
class SampleLoadRequest(BaseModel):
    sample_id: str


class TargetValidateRequest(BaseModel):
    target_column: str


class TrainRequest(BaseModel):
    target_column: str
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)


class ConfusionMatrixRequest(BaseModel):
    model_name: Optional[str] = None


class ExplainRequest(BaseModel):
    model_name: Optional[str] = None
    compute_shap: bool = True
    row_idx: Optional[int] = Field(default=None, ge=0)


class PredictRequest(BaseModel):
    model_name: Optional[str] = None
    features: Dict[str, Any]


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _require_session(session_id: str) -> dict:
    try:
        return load_session(session_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail={"message": str(exc), "code": "session_not_found"},
        ) from exc


def _require_trained(session: dict) -> dict:
    if not session.get("fitted_models") or session.get("results_df") is None:
        raise HTTPException(
            status_code=400,
            detail={
                "message": "Models have not been trained for this session yet.",
                "code": "models_not_trained",
            },
        )
    return session


def _figure_to_dict(fig) -> Optional[dict]:
    if fig is None:
        return None
    if isinstance(fig, dict):
        return sanitize_for_json(fig)
    return json.loads(fig.to_json())


def _df_records(df, max_rows: Optional[int] = None) -> list:
    if df is None or df.empty:
        return []
    subset = df.head(max_rows) if max_rows else df
    return sanitize_for_json(subset.to_dict(orient="records"))


def _build_validation_payload(df) -> dict:
    from src import data_validator

    validation = data_validator.run_full_validation(df)
    dup_info = validation["duplicates"]
    return sanitize_for_json(
        {
            "missing_values": _df_records(validation["missing_values"]),
            "duplicates": {
                "n_duplicates": dup_info["n_duplicates"],
                "percent_duplicates": dup_info["percent_duplicates"],
                "sample_rows": _df_records(dup_info["duplicate_rows"], max_rows=20),
            },
            "outliers": _df_records(validation["outliers"]),
            "dtype_summary": _df_records(validation["dtype_summary"]),
        }
    )


def _initialize_session(
    df,
    file_name: str,
    sample_id: Optional[str] = None,
    default_target: Optional[str] = None,
) -> dict:
    from src import data_loader, database

    database.init_db()
    raw_path = data_loader.save_raw_copy(df, file_name)
    info = data_loader.get_dataset_info(df)
    dataset_id = database.insert_dataset(file_name, info["n_rows"], info["n_columns"])

    suggested_target = (
        default_target
        if default_target in df.columns
        else (df.columns[-1] if len(df.columns) > 0 else None)
    )

    session_state = {
        "df": df,
        "file_name": file_name,
        "sample_id": sample_id,
        "dataset_id": dataset_id,
        "target_column": None,
        "test_size": 0.2,
        "preprocessor": None,
        "X_train": None,
        "X_test": None,
        "y_train": None,
        "y_test": None,
        "task_type": None,
        "fitted_models": None,
        "results_df": None,
        "best_model_name": None,
        "insights": None,
        "chat_history": [],
    }
    session_id = create_session(session_state)

    return sanitize_for_json(
        {
            "session_id": session_id,
            "dataset_id": dataset_id,
            "file_name": file_name,
            "sample_id": sample_id,
            "raw_copy_path": raw_path,
            "suggested_target": suggested_target,
            "info": info,
            "preview_rows": _df_records(df, max_rows=25),
            "validation": _build_validation_payload(df),
        }
    )


def _compute_insights(session: dict) -> dict:
    from src import insights

    df = session["df"]
    if session.get("results_df") is not None:
        full_insights = insights.generate_full_report_insights(
            df,
            session["target_column"],
            session["task_type"],
            session["results_df"],
            session["best_model_name"],
        )
    else:
        full_insights = {
            "dataset_insights": insights.generate_dataset_insights(df),
            "model_insights": [
                "Train models in the Model Training tab to see model insights."
            ],
            "risk_opportunity_insights": [],
        }
    session["insights"] = full_insights
    return sanitize_for_json(full_insights)


# ---------------------------------------------------------------------------
# Routes: Frontend & Health
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def serve_home():
    index_path = ASSETS_DIR / "index.html"
    if not index_path.exists():
        return {"message": "Enterprise Predictive Analytics Platform API is running."}
    return FileResponse(str(index_path))


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "service": "Enterprise Predictive Analytics Platform",
        "python_version": sys.version.split()[0],
        "vercel": bool(os.environ.get("VERCEL") or os.environ.get("VERCEL_ENV")),
    }


@app.get("/api/samples")
def get_samples():
    return {"samples": list_sample_datasets()}


# ---------------------------------------------------------------------------
# Routes: Dataset Ingestion & Validation
# ---------------------------------------------------------------------------
@app.post("/api/sessions/sample")
def load_sample_session(payload: SampleLoadRequest):
    try:
        df, meta = load_sample_dataframe(payload.sample_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return _initialize_session(
        df,
        file_name=meta["file_name"],
        sample_id=meta["id"],
        default_target=meta["default_target"],
    )


@app.post("/api/sessions/upload")
async def upload_dataset(file: UploadFile = File(...)):
    from src import data_loader

    file_name = os.path.basename(file.filename or "dataset.csv")
    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File exceeds 4 MB serverless request limit. Please upload a smaller CSV/Excel file.",
        )

    try:
        df = data_loader.load_dataset(io.BytesIO(content), file_name=file_name)
    except data_loader.DataLoaderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return _initialize_session(df, file_name=file_name)


@app.get("/api/sessions/{session_id}/validation")
def get_validation(session_id: str):
    session = _require_session(session_id)
    return _build_validation_payload(session["df"])


@app.post("/api/sessions/{session_id}/validate-target")
def validate_target(session_id: str, payload: TargetValidateRequest):
    from src import data_validator

    session = _require_session(session_id)
    result = data_validator.validate_target_column(session["df"], payload.target_column)
    if result["valid"]:
        session["target_column"] = payload.target_column
        save_session(session_id, session)
    return sanitize_for_json(result)


# ---------------------------------------------------------------------------
# Routes: Exploratory Data Analysis (EDA)
# ---------------------------------------------------------------------------
@app.get("/api/sessions/{session_id}/eda")
def run_eda(
    session_id: str,
    dist_col: Optional[str] = Query(default=None),
    box_col: Optional[str] = Query(default=None),
    group_by: Optional[str] = Query(default=None),
    cat_col: Optional[str] = Query(default=None),
):
    from src import eda

    session = _require_session(session_id)
    df = session["df"]

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    selected_dist = dist_col if dist_col in numeric_cols else (numeric_cols[0] if numeric_cols else None)
    selected_box = box_col if box_col in numeric_cols else (numeric_cols[0] if numeric_cols else None)
    selected_group = group_by if (group_by and group_by in categorical_cols) else None
    selected_cat = cat_col if cat_col in categorical_cols else (categorical_cols[0] if categorical_cols else None)

    summary_df = eda.get_summary_statistics(df)
    summary_rows = []
    if not summary_df.empty:
        summary_rows = sanitize_for_json(
            summary_df.reset_index().rename(columns={"index": "column"}).to_dict(orient="records")
        )

    return sanitize_for_json(
        {
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "selected": {
                "dist_col": selected_dist,
                "box_col": selected_box,
                "group_by": selected_group,
                "cat_col": selected_cat,
            },
            "summary_statistics": summary_rows,
            "correlation_heatmap": _figure_to_dict(eda.get_correlation_heatmap(df)),
            "distribution_chart": (
                _figure_to_dict(eda.get_distribution_chart(df, selected_dist))
                if selected_dist
                else None
            ),
            "boxplot_chart": (
                _figure_to_dict(eda.get_boxplot(df, selected_box, selected_group))
                if selected_box
                else None
            ),
            "value_counts_chart": (
                _figure_to_dict(eda.get_value_counts_chart(df, selected_cat))
                if selected_cat
                else None
            ),
            "top_insights": eda.generate_top_insights(df),
        }
    )


# ---------------------------------------------------------------------------
# Routes: Training, Evaluation & Single-Record Prediction
# ---------------------------------------------------------------------------
@app.post("/api/sessions/{session_id}/train")
def train_models(session_id: str, payload: TrainRequest):
    from src import data_validator, database, evaluation, model_trainer, preprocessing

    session = _require_session(session_id)
    df = session["df"]

    target_check = data_validator.validate_target_column(df, payload.target_column)
    if not target_check["valid"]:
        raise HTTPException(status_code=400, detail=target_check["message"])

    try:
        preprocessor = preprocessing.Preprocessor()
        X_train, X_test, y_train, y_test = preprocessor.fit_transform(
            df, payload.target_column, test_size=payload.test_size
        )
        fitted_models = model_trainer.train_all_models(
            X_train, y_train, preprocessor.task_type
        )
        results_df = evaluation.evaluate_all_models(
            fitted_models, X_test, y_test, preprocessor.task_type
        )
        best_model_name = evaluation.get_best_model_name(
            results_df, preprocessor.task_type
        )
    except Exception as exc:
        LOGGER.exception("Model training failed")
        raise HTTPException(status_code=400, detail=f"Training failed: {exc}") from exc

    database.init_db()
    if session.get("dataset_id"):
        database.insert_model_results(
            session["dataset_id"], results_df, preprocessor.task_type, best_model_name
        )

    session.update(
        {
            "target_column": payload.target_column,
            "test_size": payload.test_size,
            "preprocessor": preprocessor,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "task_type": preprocessor.task_type,
            "fitted_models": fitted_models,
            "results_df": results_df,
            "best_model_name": best_model_name,
        }
    )
    insights_payload = _compute_insights(session)
    save_session(session_id, session)

    cm_fig = None
    if preprocessor.task_type == "classification":
        class_names = (
            list(preprocessor.target_encoder.classes_)
            if preprocessor.target_encoder is not None
            else None
        )
        cm_fig = _figure_to_dict(
            evaluation.get_confusion_matrix_chart(
                fitted_models[best_model_name], X_test, y_test, class_names=class_names
            )
        )

    results_records = sanitize_for_json(
        results_df.reset_index().to_dict(orient="records")
    )

    # Feature schema for live single-row prediction form
    feature_schema = []
    for col in preprocessor.feature_columns:
        if col in preprocessor.numeric_columns:
            med = float(df[col].dropna().median()) if not df[col].dropna().empty else 0.0
            feature_schema.append(
                {"name": col, "type": "numeric", "default": round(med, 3)}
            )
        else:
            choices = df[col].dropna().astype(str).unique().tolist()[:30]
            feature_schema.append(
                {
                    "name": col,
                    "type": "categorical",
                    "choices": choices,
                    "default": choices[0] if choices else "",
                }
            )

    return sanitize_for_json(
        {
            "task_type": preprocessor.task_type,
            "best_model_name": best_model_name,
            "model_names": list(fitted_models.keys()),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "feature_columns": preprocessor.feature_columns,
            "feature_schema": feature_schema,
            "results": results_records,
            "confusion_matrix": cm_fig,
            "insights": insights_payload,
        }
    )


@app.post("/api/sessions/{session_id}/confusion-matrix")
def get_confusion_matrix(session_id: str, payload: ConfusionMatrixRequest):
    from src import evaluation

    session = _require_trained(_require_session(session_id))
    if session["task_type"] != "classification":
        raise HTTPException(
            status_code=400, detail="Confusion matrix is only available for classification."
        )

    model_name = payload.model_name or session["best_model_name"]
    model = session["fitted_models"].get(model_name)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")

    preprocessor = session["preprocessor"]
    class_names = (
        list(preprocessor.target_encoder.classes_)
        if preprocessor.target_encoder is not None
        else None
    )
    fig = evaluation.get_confusion_matrix_chart(
        model, session["X_test"], session["y_test"], class_names=class_names
    )
    return sanitize_for_json({"model_name": model_name, "chart": _figure_to_dict(fig)})


@app.post("/api/sessions/{session_id}/predict")
def predict_single(session_id: str, payload: PredictRequest):
    import pandas as pd

    session = _require_trained(_require_session(session_id))
    preprocessor = session["preprocessor"]
    model_name = payload.model_name or session["best_model_name"]
    model = session["fitted_models"].get(model_name)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")

    row_data = {}
    for col in preprocessor.feature_columns:
        val = payload.features.get(col)
        if col in preprocessor.numeric_columns:
            try:
                row_data[col] = float(val) if val not in (None, "") else 0.0
            except (TypeError, ValueError) as exc:
                raise HTTPException(
                    status_code=400, detail=f"Invalid numeric value for '{col}'."
                ) from exc
        else:
            row_data[col] = str(val) if val not in (None, "") else "missing"

    X_new = preprocessor.transform_new(pd.DataFrame([row_data]))
    raw_pred = model.predict(X_new)
    decoded_pred = preprocessor.decode_target(raw_pred)
    prediction_val = decoded_pred[0]

    probabilities = None
    if session["task_type"] == "classification" and hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_new)[0]
        if preprocessor.target_encoder is not None:
            labels = list(preprocessor.target_encoder.classes_)
        elif hasattr(model, "classes_"):
            labels = [str(c) for c in model.classes_]
        else:
            labels = [str(i) for i in range(len(probs))]
        probabilities = [
            {"label": str(lbl), "probability": round(float(p), 4)}
            for lbl, p in zip(labels, probs)
        ]

    return sanitize_for_json(
        {
            "model_name": model_name,
            "task_type": session["task_type"],
            "prediction": prediction_val,
            "probabilities": probabilities,
        }
    )


# ---------------------------------------------------------------------------
# Routes: Explainability, Insights & Chat
# ---------------------------------------------------------------------------
@app.post("/api/sessions/{session_id}/explain")
def explain_model(session_id: str, payload: ExplainRequest):
    from src import explainability

    session = _require_trained(_require_session(session_id))
    model_name = payload.model_name or session["best_model_name"]
    model = session["fitted_models"].get(model_name)
    if model is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found.")

    X_train = session["X_train"]
    X_test = session["X_test"]
    feature_names = X_train.columns.tolist()

    importance_df = explainability.get_feature_importance(model, feature_names)
    importance_chart = (
        _figure_to_dict(explainability.get_feature_importance_chart(importance_df))
        if not importance_df.empty
        else None
    )

    shap_chart = None
    shap_error = None
    if payload.compute_shap:
        try:
            sample_size = min(100, len(X_test))
            X_sample = (
                X_test.sample(sample_size, random_state=42)
                if len(X_test) > sample_size
                else X_test
            )
            shap_values = explainability.compute_shap_values(model, X_sample)
            shap_chart = _figure_to_dict(
                explainability.get_shap_summary_chart(shap_values, X_sample)
            )
        except Exception as exc:
            shap_error = f"SHAP computation failed for this model type: {exc}"

    single_explanation = None
    single_error = None
    if payload.row_idx is not None:
        if payload.row_idx >= len(X_test):
            raise HTTPException(
                status_code=400,
                detail=f"row_idx must be between 0 and {len(X_test) - 1}.",
            )
        try:
            instance = X_test.iloc[[payload.row_idx]]
            exp_df = explainability.explain_single_prediction(
                model, instance, feature_names, X_background=X_test
            )
            single_explanation = _df_records(exp_df)
        except Exception as exc:
            single_error = f"Could not generate explanation: {exc}"

    return sanitize_for_json(
        {
            "model_name": model_name,
            "test_set_length": int(len(X_test)),
            "feature_importance": _df_records(importance_df),
            "feature_importance_chart": importance_chart,
            "shap_summary_chart": shap_chart,
            "shap_error": shap_error,
            "single_explanation": single_explanation,
            "single_error": single_error,
        }
    )


@app.get("/api/sessions/{session_id}/insights")
def get_insights(session_id: str):
    session = _require_session(session_id)
    result = _compute_insights(session)
    save_session(session_id, session)
    return result


@app.post("/api/sessions/{session_id}/chat")
def chat_with_data(session_id: str, payload: ChatRequest):
    from src import chatbot

    session = _require_session(session_id)
    bot = chatbot.DataChatbot(session["df"])
    answer = bot.answer(payload.question)
    history = session.setdefault("chat_history", [])
    history.append({"role": "user", "content": payload.question})
    history.append({"role": "assistant", "content": answer})
    save_session(session_id, session)
    return sanitize_for_json({"answer": answer, "chat_history": history})


# ---------------------------------------------------------------------------
# Routes: Reports & Downloads
# ---------------------------------------------------------------------------
@app.get("/api/sessions/{session_id}/reports/cleaned-csv")
def download_cleaned_csv(session_id: str):
    from src import report_generator

    session = _require_session(session_id)
    out_path = get_writable_path("data", "processed", f"{session_id}_cleaned_dataset.csv")
    csv_path = report_generator.export_cleaned_dataset(session["df"], output_path=out_path)
    with open(csv_path, "rb") as f:
        data = f.read()
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="cleaned_dataset.csv"'},
    )


@app.get("/api/sessions/{session_id}/reports/model-results-csv")
def download_model_results_csv(session_id: str):
    from src import report_generator

    session = _require_trained(_require_session(session_id))
    out_path = get_writable_path("reports", f"{session_id}_model_results.csv")
    csv_path = report_generator.export_model_results(
        session["results_df"], output_path=out_path
    )
    with open(csv_path, "rb") as f:
        data = f.read()
    return Response(
        content=data,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="model_results.csv"'},
    )


@app.get("/api/sessions/{session_id}/reports/pdf")
def download_pdf_report(session_id: str):
    from src import data_loader, report_generator

    session = _require_trained(_require_session(session_id))
    dataset_info = data_loader.get_dataset_info(session["df"])
    full_insights = session.get("insights") or _compute_insights(session)
    out_path = get_writable_path("reports", f"{session_id}_analytics_report.pdf")
    pdf_path = report_generator.generate_pdf_report(
        dataset_info,
        full_insights,
        session["results_df"],
        session["best_model_name"],
        session["task_type"],
        output_path=out_path,
    )
    with open(pdf_path, "rb") as f:
        data = f.read()
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="analytics_report.pdf"'},
    )


# ---------------------------------------------------------------------------
# Routes: History (SQLite)
# ---------------------------------------------------------------------------
@app.get("/api/history")
def get_history(dataset_id: Optional[int] = Query(default=None)):
    from src import database

    database.init_db()
    datasets = database.get_all_datasets()
    selected_id = dataset_id
    if selected_id is None and datasets:
        selected_id = datasets[0]["id"]
    model_results = (
        database.get_model_results_for_dataset(selected_id)
        if selected_id is not None
        else []
    )
    action_log = database.get_full_history()
    return sanitize_for_json(
        {
            "datasets": datasets,
            "selected_dataset_id": selected_id,
            "model_results": model_results,
            "history": action_log,
        }
    )
