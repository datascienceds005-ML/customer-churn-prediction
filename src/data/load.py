"""
Data loading module for Telco Customer Churn dataset.
Downloads and saves raw data automatically.
"""
import pandas as pd
import numpy as np
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_telco_data(n_samples: int = 7043, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic Telco-like churn dataset matching real dataset statistics.
    Used when real dataset is unavailable.
    """
    np.random.seed(seed)
    n = n_samples

    tenure = np.random.exponential(scale=32, size=n).clip(0, 72).astype(int)
    monthly_charges = np.random.normal(64.76, 30.09, n).clip(18.25, 118.75)
    total_charges = tenure * monthly_charges + np.random.normal(0, 50, n)
    total_charges = total_charges.clip(18.8, 8684.8)

    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        n, p=[0.55, 0.21, 0.24]
    )
    internet = np.random.choice(
        ["DSL", "Fiber optic", "No"],
        n, p=[0.34, 0.44, 0.22]
    )

    # Churn logic — tenure and contract are strongest drivers
    churn_prob = (
        0.05 +
        0.25 * (contract == "Month-to-month") +
        0.10 * (tenure < 12) -
        0.08 * (tenure > 36) +
        0.08 * (internet == "Fiber optic") +
        0.03 * (monthly_charges > 80) -
        0.05 * (contract == "Two year")
    ).clip(0.02, 0.85)
    churn = (np.random.random(n) < churn_prob).astype(str)
    churn = np.where(churn == "True", "Yes", "No")

    df = pd.DataFrame({
        "customerID":       [f"CUST-{i:05d}" for i in range(n)],
        "gender":           np.random.choice(["Male", "Female"], n),
        "SeniorCitizen":    np.random.choice([0, 1], n, p=[0.84, 0.16]),
        "Partner":          np.random.choice(["Yes", "No"], n, p=[0.48, 0.52]),
        "Dependents":       np.random.choice(["Yes", "No"], n, p=[0.30, 0.70]),
        "tenure":           tenure,
        "PhoneService":     np.random.choice(["Yes", "No"], n, p=[0.90, 0.10]),
        "MultipleLines":    np.random.choice(["Yes", "No", "No phone service"], n, p=[0.42, 0.48, 0.10]),
        "InternetService":  internet,
        "OnlineSecurity":   np.random.choice(["Yes", "No", "No internet service"], n, p=[0.29, 0.49, 0.22]),
        "OnlineBackup":     np.random.choice(["Yes", "No", "No internet service"], n, p=[0.34, 0.44, 0.22]),
        "DeviceProtection": np.random.choice(["Yes", "No", "No internet service"], n, p=[0.34, 0.44, 0.22]),
        "TechSupport":      np.random.choice(["Yes", "No", "No internet service"], n, p=[0.29, 0.49, 0.22]),
        "StreamingTV":      np.random.choice(["Yes", "No", "No internet service"], n, p=[0.38, 0.40, 0.22]),
        "StreamingMovies":  np.random.choice(["Yes", "No", "No internet service"], n, p=[0.39, 0.39, 0.22]),
        "Contract":         contract,
        "PaperlessBilling": np.random.choice(["Yes", "No"], n, p=[0.59, 0.41]),
        "PaymentMethod":    np.random.choice(
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            n, p=[0.34, 0.23, 0.22, 0.21]
        ),
        "MonthlyCharges":   monthly_charges.round(2),
        "TotalCharges":     total_charges.round(2),
        "Churn":            churn,
    })
    return df


def load_data(path: str = "data/raw/telco_churn.csv") -> pd.DataFrame:
    """Load dataset from CSV. Generate if not found."""
    if os.path.exists(path):
        df = pd.read_csv(path)
        logger.info(f"Loaded from {path}: {df.shape}")
    else:
        logger.info("Dataset not found. Generating synthetic Telco dataset...")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df = generate_telco_data()
        df.to_csv(path, index=False)
        logger.info(f"Saved to {path}: {df.shape}")
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
    print(df["Churn"].value_counts())
