"""
sample_data.py
--------------
Built-in synthetic tabular datasets for instant one-click evaluation of
the Enterprise Predictive Analytics Platform.
"""

import numpy as np
import pandas as pd


SAMPLE_CATALOG = {
    "telco_churn": {
        "id": "telco_churn",
        "name": "Telco Customer Churn",
        "file_name": "telco_customer_churn.csv",
        "task_hint": "classification",
        "default_target": "churn",
        "description": "320 customer records with tenure, billing, contract type, and churn target.",
    },
    "house_prices": {
        "id": "house_prices",
        "name": "Real Estate Valuation",
        "file_name": "house_prices.csv",
        "task_hint": "regression",
        "default_target": "price_usd",
        "description": "320 residential property records with square footage, neighborhood, and sale price.",
    },
    "fraud_risk": {
        "id": "fraud_risk",
        "name": "Payment Fraud Risk",
        "file_name": "payment_fraud_risk.csv",
        "task_hint": "classification",
        "default_target": "is_fraud",
        "description": "360 card transaction records with risk velocity, amount, channel, and fraud label.",
    },
}


def list_sample_datasets() -> list:
    """Return metadata for all built-in sample datasets."""
    return list(SAMPLE_CATALOG.values())


def load_sample_dataframe(sample_id: str) -> tuple[pd.DataFrame, dict]:
    """Generate a deterministic synthetic DataFrame for a catalog sample ID."""
    if sample_id not in SAMPLE_CATALOG:
        raise KeyError(f"Unknown sample dataset '{sample_id}'.")

    rng = np.random.default_rng(42)
    meta = SAMPLE_CATALOG[sample_id]

    if sample_id == "telco_churn":
        n = 320
        tenure = rng.integers(1, 72, n)
        monthly_charges = np.round(rng.uniform(22.0, 118.0, n), 2)
        contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.5, 0.28, 0.22])
        support_tickets = rng.poisson(1.6, n)
        internet_service = rng.choice(["Fiber optic", "DSL", "None"], n, p=[0.48, 0.37, 0.15])
        autopay = rng.choice(["Yes", "No"], n, p=[0.56, 0.44])

        logit = (
            -0.04 * tenure
            + 0.025 * monthly_charges
            + 0.55 * support_tickets
            + np.where(contract == "Month-to-month", 1.1, -0.7)
            + np.where(internet_service == "Fiber optic", 0.35, -0.15)
            - 1.2
        )
        prob = 1 / (1 + np.exp(-logit))
        churn = np.where(rng.random(n) < prob, "Yes", "No")

        df = pd.DataFrame(
            {
                "tenure_months": tenure.astype(float),
                "monthly_charges": monthly_charges,
                "total_charges": np.round(tenure * monthly_charges + rng.normal(0, 45, n), 2),
                "support_tickets": support_tickets,
                "contract_type": contract,
                "internet_service": internet_service,
                "autopay": autopay,
                "churn": churn,
            }
        )
        df.loc[rng.choice(n, 10, replace=False), "total_charges"] = np.nan
        df.loc[rng.choice(n, 6, replace=False), "tenure_months"] = np.nan
        return df, meta

    if sample_id == "house_prices":
        n = 320
        sqft = rng.integers(750, 4200, n).astype(float)
        bedrooms = rng.integers(1, 6, n)
        bathrooms = np.round(bedrooms * 0.75 + rng.uniform(0.5, 1.5, n), 1)
        age_years = rng.integers(0, 65, n)
        neighborhood = rng.choice(["Downtown", "Suburb", "Lakeside", "Midtown"], n)
        garage_cars = rng.choice([0, 1, 2, 3], n, p=[0.1, 0.32, 0.45, 0.13])

        neighborhood_premium = pd.Series(neighborhood).map(
            {"Downtown": 65000, "Lakeside": 95000, "Midtown": 42000, "Suburb": 18000}
        ).to_numpy()

        price = (
            85000
            + sqft * 185
            + bedrooms * 14000
            + bathrooms * 11000
            + garage_cars * 12500
            - age_years * 950
            + neighborhood_premium
            + rng.normal(0, 18000, n)
        )

        df = pd.DataFrame(
            {
                "sqft": sqft,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "age_years": age_years,
                "garage_cars": garage_cars,
                "neighborhood": neighborhood,
                "price_usd": np.round(np.maximum(price, 75000), 2),
            }
        )
        df.loc[rng.choice(n, 8, replace=False), "sqft"] = np.nan
        return df, meta

    # fraud_risk
    n = 360
    amount = np.round(rng.exponential(140, n) + 10, 2)
    velocity_24h = rng.poisson(2.1, n)
    distance_km = np.round(rng.exponential(35, n), 1)
    channel = rng.choice(["Online", "POS", "Mobile", "ATM"], n, p=[0.42, 0.3, 0.2, 0.08])
    is_international = rng.choice([0, 1], n, p=[0.82, 0.18])
    merchant_risk = np.round(rng.uniform(0.05, 0.95, n), 3)

    logit = (
        0.008 * amount
        + 0.45 * velocity_24h
        + 0.012 * distance_km
        + 1.3 * is_international
        + 2.2 * merchant_risk
        + np.where(channel == "Online", 0.65, -0.3)
        - 4.4
    )
    prob = 1 / (1 + np.exp(-logit))
    is_fraud = (rng.random(n) < prob).astype(int)

    df = pd.DataFrame(
        {
            "transaction_amount": amount,
            "velocity_24h": velocity_24h,
            "distance_from_home_km": distance_km,
            "merchant_risk_score": merchant_risk,
            "is_international": is_international,
            "channel": channel,
            "is_fraud": is_fraud,
        }
    )
    df.loc[rng.choice(n, 9, replace=False), "distance_from_home_km"] = np.nan
    return df, meta
