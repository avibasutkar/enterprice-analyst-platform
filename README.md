# 📊 Enterprise Predictive Analytics Platform

An end-to-end, production-ready AI/ML web application that lets users upload any tabular dataset (CSV or Excel) and automatically run data validation, exploratory data analysis, multi-model training, evaluation, explainable AI, AI-generated insights, a natural-language chat interface, and downloadable PDF reporting — all from a single Streamlit dashboard.

---

## 🚀 Project Overview

The Enterprise Predictive Analytics Platform (EPAP) is designed to simulate a real-world, enterprise-grade analytics tool that a Data Analyst, BI Developer, or ML Engineer would build for business stakeholders. Instead of writing one-off notebooks, a user can upload a dataset and get:

- Automated data cleaning & validation
- Rich exploratory visualizations
- Six trained ML models per task (classification or regression), auto-selected
- Explainability via SHAP and feature importance
- Plain-English AI insights about the data and the models
- A chatbot that answers questions about the dataset
- One-click PDF/CSV report downloads
- A persistent history of every dataset and model run (SQLite)

---

## ✨ Features

1. **Dataset Upload** — CSV/Excel support, instant preview, shape & dtype summary
2. **Data Validation** — missing values, duplicates, IQR outlier detection, dtype/cardinality summary, target column validation
3. **Preprocessing** — median/mode imputation, label encoding, standard scaling, automatic classification/regression detection, train/test split
4. **EDA** — summary statistics, correlation heatmap, distribution charts, boxplots, value counts, auto-generated insights
5. **Model Training** — 6 models per task trained automatically:
   - Classification: Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost
   - Regression: Linear Regression, Decision Tree Regressor, Random Forest Regressor, XGBoost Regressor, LightGBM Regressor, CatBoost Regressor
6. **Evaluation** — Accuracy/Precision/Recall/F1/ROC-AUC/Confusion Matrix (classification) or MAE/MSE/RMSE/R² (regression), with automatic best-model selection
7. **Explainability** — native feature importance + SHAP value visualizations, including single-prediction explanations
8. **AI Insights** — rule-based, deterministic plain-English narrative covering dataset trends, model performance, and business risks/opportunities
9. **Chat with Data** — ask natural-language questions ("What's the average of income?", "How many missing values are there?") and get statistic-backed answers
10. **Reports** — downloadable PDF report, cleaned dataset CSV, and model results CSV
11. **Database** — SQLite-backed history of every upload, model run, and user action
12. **Deployment-ready** — Dockerfile, requirements.txt, clean modular `src/` structure

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| UI / App Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost, LightGBM, CatBoost |
| Explainability | SHAP |
| Visualization | Plotly |
| Reporting | fpdf2 |
| Database | SQLite |
| Optional API Layer | FastAPI |
| Containerization | Docker |

---

## 📁 Folder Structure

```
Enterprise-Predictive-Analytics-Platform/
│
├── app.py                      # Main Streamlit application (10 tabs)
├── requirements.txt
├── README.md
├── .gitignore
├── Dockerfile
│
├── data/
│   ├── raw/                    # Raw uploaded datasets (auto-saved copies)
│   └── processed/              # Cleaned/exported datasets
│
├── models/                     # (Optional) persisted model artifacts
├── reports/                    # Generated PDF/CSV reports
├── database/
│   └── app.db                  # SQLite database (auto-created)
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # CSV/Excel ingestion & dataset metadata
│   ├── data_validator.py       # Missing values, duplicates, outliers, dtypes
│   ├── preprocessing.py        # Imputation, encoding, scaling, train/test split
│   ├── eda.py                  # Summary stats, correlations, charts, insights
│   ├── model_trainer.py        # Multi-model training (classification/regression)
│   ├── evaluation.py           # Metrics, confusion matrix, best model selection
│   ├── explainability.py       # Feature importance & SHAP explanations
│   ├── insights.py             # Plain-English AI insight generation
│   ├── chatbot.py              # Rule-based "chat with your data" engine
│   ├── report_generator.py     # PDF/CSV report generation
│   ├── database.py             # SQLite persistence layer
│   └── utils.py                # Shared helpers (logging, task detection, IO)
│
├── notebooks/
│   └── experimentation.ipynb   # Notebook for prototyping pipeline changes
│
└── tests/
    └── test_pipeline.py        # Pytest unit tests for the core pipeline
```

---

## ⚙️ Installation Steps

```bash
# 1. Clone the repository
git clone https://github.com/avibasutkar/Enterprise-Predictive-Analytics-Platform.git
cd Enterprise-Predictive-Analytics-Platform

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

> **Note:** LightGBM and CatBoost may require build tools on some systems (e.g. `build-essential` on Linux, or Microsoft C++ Build Tools on Windows). If you hit install errors, try `pip install --upgrade pip setuptools wheel` first.

---

## ▶️ How to Run

### FastAPI + Web Dashboard (Vercel-ready)

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Then open `http://localhost:8000` (or `http://localhost:8000/docs` for Swagger API docs).

### Streamlit Dashboard (Original UI)

```bash
pip install -r requirements-streamlit.txt
streamlit run streamlit_app.py
```

Then open the URL shown in the terminal (typically `http://localhost:8501`) in your browser.

### Run the test suite

```bash
pytest tests/test_pipeline.py -v
```

### Run with Docker

```bash
docker build -t epap .
docker run -p 8501:8501 epap
```

---

## 📸 Screenshots

> _Add screenshots of each tab here after running the app locally:_
> - Upload Dataset tab
> - Data Validation tab
> - EDA tab (correlation heatmap, distributions)
> - Model Training & Evaluation tabs
> - Explainability tab (SHAP chart)
> - Chat with Data tab
> - PDF report sample

---

## 📦 Sample Dataset Suggestion

To test the platform end-to-end, try public datasets such as:
- **Classification:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (great for a Fraud/Churn Risk Analyst portfolio angle)
- **Regression:** [House Prices - Advanced Regression](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)
- **Fraud-specific:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

---

## 💻 Commands to Run the Project

```bash
# Activate environment
source venv/bin/activate

# Run the app
streamlit run app.py

# Run tests
pytest tests/test_pipeline.py -v
```

---

## 📤 GitHub Upload Commands

```bash
git init
git add .
git commit -m "Initial commit: Enterprise Predictive Analytics Platform"
git branch -M main
git remote add origin https://github.com/avibasutkar/Enterprise-Predictive-Analytics-Platform.git
git push -u origin main
```

---

## ☁️ Deployment Steps

### Streamlit Community Cloud
1. Push the repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, select the repo, branch, and set the main file path to `app.py`.
4. Click **Deploy**. Streamlit Cloud will install dependencies from `requirements.txt` automatically.

### Render
1. Push the repository to GitHub.
2. Create a new **Web Service** on [render.com](https://render.com) and connect your repo.
3. Set the **Build Command**: `pip install -r requirements.txt`
4. Set the **Start Command**: `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0`
5. Choose an appropriate instance type (LightGBM/CatBoost benefit from at least 1GB RAM) and deploy.

---

## 🔮 Future Improvements

- Add user authentication and multi-tenant dataset isolation
- Integrate an LLM-powered chatbot (optional Anthropic/OpenAI API key) for richer natural-language Q&A
- Add hyperparameter tuning (Optuna/GridSearchCV) per model
- Support time-series forecasting models (Prophet, ARIMA)
- Add model versioning and A/B comparison across runs
- Add role-based access control for enterprise deployments
- Support batch/scheduled report generation via FastAPI endpoints

---

## 📝 Resume Bullet Points

- Built an end-to-end **Enterprise Predictive Analytics Platform** in Python/Streamlit that automates data validation, EDA, multi-model training (6 algorithms including XGBoost, LightGBM, CatBoost), evaluation, and SHAP-based explainability for both classification and regression tasks.
- Designed a modular ML pipeline architecture (12+ Python modules) with automatic task-type detection, reducing manual setup time for new datasets to near zero.
- Implemented a rule-based natural-language "chat with your data" feature and an automated AI-insights engine that translates statistical findings into plain-English business insights.
- Integrated SQLite for persistent tracking of dataset uploads and model run history, and built one-click PDF/CSV reporting using fpdf2.
- Containerized the application with Docker and deployed to Streamlit Cloud/Render, demonstrating full-stack data product delivery from raw data to stakeholder-ready dashboards.

---

## 🎤 Interview Explanation

> "I built an Enterprise Predictive Analytics Platform that takes any raw CSV or Excel dataset and turns it into a fully evaluated machine learning solution without writing additional code. The pipeline automatically validates data quality, performs EDA, detects whether the problem is classification or regression, trains six candidate models per task, and picks the best one based on F1 score or R². I added explainability using SHAP so stakeholders can trust *why* a model made a decision, not just *what* it predicted. I also built a rule-based chatbot and an insights engine that summarizes statistical findings in plain English — this mirrors how a Data Analyst or Fraud Risk Analyst would need to communicate findings to non-technical business stakeholders. Everything is tracked in a SQLite database for auditability, and the whole app is containerized with Docker for deployment."

---

## 🧑‍💻 Author

Built by **Avinash Basutkar** ([@avibasutkar](https://github.com/avibasutkar)) — Computer Science & Engineering student focused on Data Analytics, Business Intelligence, and Applied Machine Learning.
