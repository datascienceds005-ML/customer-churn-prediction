"""Load saved model and predict churn for new customers."""
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

CHURN_RECOMMENDATIONS = {
    "high": [
        "🎯 Offer loyalty discount (10–20% off monthly bill)",
        "📞 Proactive outreach from retention team within 24 hours",
        "📋 Offer contract upgrade with incentive (free month)",
        "🛡️ Bundle add-on services at discounted rate",
        "💬 Schedule customer satisfaction call",
    ],
    "medium": [
        "📧 Send personalised retention email with special offer",
        "🎁 Offer complimentary service upgrade for 3 months",
        "📊 Review billing and flag any overcharges",
        "🤝 Assign dedicated account manager",
    ],
    "low": [
        "✅ Customer appears satisfied — continue monitoring",
        "📱 Send quarterly satisfaction survey",
        "🌟 Enrol in loyalty rewards programme",
    ],
}


def load_model(model_name: str = "best"):
    paths = {
        "best":   "models/best_model.joblib",
        "lr":     "models/logisticregression.joblib",
        "rf":     "models/randomforest.joblib",
        "xgb":   "models/xgboost.joblib",
        "gb":    "models/gradientboosting.joblib",
    }
    path = paths.get(model_name, "models/best_model.joblib")
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found: {path}. Run train.py first.")
    return joblib.load(path)


def predict_churn(features: dict, model_name: str = "best") -> dict:
    """Predict churn for a single customer."""
    model = load_model(model_name)
    df = pd.DataFrame([features])
    prob = float(model.predict_proba(df)[0][1])
    pred = int(model.predict(df)[0])

    if prob >= 0.70:
        risk = "high"
        risk_label = "🔴 HIGH RISK"
    elif prob >= 0.40:
        risk = "medium"
        risk_label = "🟡 MEDIUM RISK"
    else:
        risk = "low"
        risk_label = "🟢 LOW RISK"

    return {
        "churn_prediction": pred,
        "churn_probability": round(prob, 4),
        "churn_probability_pct": f"{prob*100:.1f}%",
        "risk_level": risk,
        "risk_label": risk_label,
        "recommendations": CHURN_RECOMMENDATIONS[risk],
        "will_churn": pred == 1,
    }


if __name__ == "__main__":
    sample = {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
        "Dependents": "No", "tenure": 2, "PhoneService": "Yes",
        "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No",
        "StreamingTV": "Yes", "StreamingMovies": "Yes",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5, "TotalCharges": 171.0,
    }
    result = predict_churn(sample)
    print(f"Churn Risk: {result['risk_label']}")
    print(f"Probability: {result['churn_probability_pct']}")
    print("Recommendations:")
    for r in result["recommendations"]:
        print(f"  {r}")
