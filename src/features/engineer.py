"""
Feature engineering for Telco Churn prediction.
Creates business-meaningful churn-related features.
"""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def add_service_count(df: pd.DataFrame) -> pd.DataFrame:
    """
    Total number of active services.
    More services = higher switching cost = lower churn.
    """
    service_cols = [
        "PhoneService", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    available = [c for c in service_cols if c in df.columns]
    if available:
        df["ServiceCount"] = df[available].apply(
            lambda row: sum(1 for v in row if v == "Yes"), axis=1
        )
    return df


def add_addon_count(df: pd.DataFrame) -> pd.DataFrame:
    """
    Premium add-on services count (security, backup, protection, support).
    Add-ons increase perceived value and reduce churn probability.
    """
    addon_cols = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
    available = [c for c in addon_cols if c in df.columns]
    if available:
        df["AddOnCount"] = df[available].apply(
            lambda row: sum(1 for v in row if v == "Yes"), axis=1
        )
    return df


def add_monthly_charges_per_service(df: pd.DataFrame) -> pd.DataFrame:
    """Cost per service — high spend per service signals poor value perception."""
    if "MonthlyCharges" in df.columns and "ServiceCount" in df.columns:
        df["ChargesPerService"] = df.apply(
            lambda r: r["MonthlyCharges"] / r["ServiceCount"]
            if r["ServiceCount"] > 0 else r["MonthlyCharges"], axis=1
        ).round(2)
    return df


def add_clv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Customer Lifetime Value estimate = tenure * monthly charges.
    High CLV customers are highest priority for retention.
    """
    if "tenure" in df.columns and "MonthlyCharges" in df.columns:
        df["CLV"] = (df["tenure"] * df["MonthlyCharges"]).round(2)
    return df


def add_avg_monthly_spend(df: pd.DataFrame) -> pd.DataFrame:
    """Average monthly spend = TotalCharges / tenure (avoids divide-by-zero)."""
    if "TotalCharges" in df.columns and "tenure" in df.columns:
        df["AvgMonthlySpend"] = df.apply(
            lambda r: r["TotalCharges"] / r["tenure"] if r["tenure"] > 0 else r["MonthlyCharges"],
            axis=1
        ).round(2)
    return df


def add_contract_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Contract risk score: Month-to-month=3 (high risk), One year=2, Two year=1 (low risk).
    No commitment = easier to leave.
    """
    risk_map = {"Month-to-month": 3, "One year": 2, "Two year": 1}
    if "Contract" in df.columns:
        df["ContractRisk"] = df["Contract"].map(risk_map).fillna(2)
    return df


def add_loyalty_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Loyalty score based on tenure:
    <12 months = 1 (new, high risk), 12-24 = 2, 24-48 = 3, >48 = 4 (loyal).
    """
    if "tenure" in df.columns:
        df["LoyaltyScore"] = pd.cut(
            df["tenure"],
            bins=[-1, 12, 24, 48, 1000],
            labels=[1, 2, 3, 4]
        ).astype(int)
    return df


def add_paperless_electronic_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Paperless billing + electronic check = higher churn risk (ease of cancellation).
    """
    if "PaperlessBilling" in df.columns and "PaymentMethod" in df.columns:
        df["DigitalRisk"] = (
            (df["PaperlessBilling"] == "Yes") &
            (df["PaymentMethod"] == "Electronic check")
        ).astype(int)
    return df


def add_has_internet(df: pd.DataFrame) -> pd.DataFrame:
    """Binary: customer has internet service."""
    if "InternetService" in df.columns:
        df["HasInternet"] = (df["InternetService"] != "No").astype(int)
    return df


def add_fiber_optic(df: pd.DataFrame) -> pd.DataFrame:
    """Fiber optic customers have highest churn rate — price sensitivity."""
    if "InternetService" in df.columns:
        df["IsFiberOptic"] = (df["InternetService"] == "Fiber optic").astype(int)
    return df


def add_senior_no_support(df: pd.DataFrame) -> pd.DataFrame:
    """Senior citizen without tech support = high-risk combination."""
    if "SeniorCitizen" in df.columns and "TechSupport" in df.columns:
        df["SeniorNoSupport"] = (
            (df["SeniorCitizen"] == 1) & (df["TechSupport"] == "No")
        ).astype(int)
    return df


def add_monthly_charge_tier(df: pd.DataFrame) -> pd.DataFrame:
    """Spending tier: Low/Medium/High/Premium."""
    if "MonthlyCharges" in df.columns:
        df["ChargesTier"] = pd.cut(
            df["MonthlyCharges"],
            bins=[0, 35, 65, 85, 1000],
            labels=["Low", "Medium", "High", "Premium"]
        ).astype(str)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run complete feature engineering pipeline."""
    df = df.copy()
    df = add_service_count(df)
    df = add_addon_count(df)
    df = add_clv(df)
    df = add_avg_monthly_spend(df)
    df = add_monthly_charges_per_service(df)
    df = add_contract_risk(df)
    df = add_loyalty_score(df)
    df = add_paperless_electronic_risk(df)
    df = add_has_internet(df)
    df = add_fiber_optic(df)
    df = add_senior_no_support(df)
    df = add_monthly_charge_tier(df)
    new_cols = [
        "ServiceCount","AddOnCount","CLV","AvgMonthlySpend","ChargesPerService",
        "ContractRisk","LoyaltyScore","DigitalRisk","HasInternet","IsFiberOptic",
        "SeniorNoSupport","ChargesTier",
    ]
    added = [c for c in new_cols if c in df.columns]
    logger.info(f"Feature engineering complete. Added: {added}")
    return df
