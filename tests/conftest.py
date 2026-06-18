import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def sample_df():
    """Small churn dataframe for testing."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame({
        "gender":           np.random.choice(["Male","Female"], n),
        "SeniorCitizen":    np.random.choice([0,1], n),
        "Partner":          np.random.choice(["Yes","No"], n),
        "Dependents":       np.random.choice(["Yes","No"], n),
        "tenure":           np.random.randint(0, 73, n),
        "PhoneService":     np.random.choice(["Yes","No"], n),
        "MultipleLines":    np.random.choice(["Yes","No","No phone service"], n),
        "InternetService":  np.random.choice(["DSL","Fiber optic","No"], n),
        "OnlineSecurity":   np.random.choice(["Yes","No","No internet service"], n),
        "OnlineBackup":     np.random.choice(["Yes","No","No internet service"], n),
        "DeviceProtection": np.random.choice(["Yes","No","No internet service"], n),
        "TechSupport":      np.random.choice(["Yes","No","No internet service"], n),
        "StreamingTV":      np.random.choice(["Yes","No","No internet service"], n),
        "StreamingMovies":  np.random.choice(["Yes","No","No internet service"], n),
        "Contract":         np.random.choice(["Month-to-month","One year","Two year"], n),
        "PaperlessBilling": np.random.choice(["Yes","No"], n),
        "PaymentMethod":    np.random.choice(["Electronic check","Mailed check",
                                              "Bank transfer (automatic)","Credit card (automatic)"], n),
        "MonthlyCharges":   np.random.uniform(18, 119, n).round(2),
        "TotalCharges":     np.random.uniform(0, 8700, n).round(2),
        "Churn":            np.random.choice([0, 1], n, p=[0.73, 0.27]),
    })
