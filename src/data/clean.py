"""Data cleaning module for Telco Churn dataset."""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


def drop_customer_id(df: pd.DataFrame) -> pd.DataFrame:
    """Remove non-predictive ID column."""
    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)
    return df


def fix_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """
    TotalCharges is sometimes loaded as string with spaces.
    Convert to numeric, fill NaN (new customers with tenure=0) with 0.
    """
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        nulls = df["TotalCharges"].isnull().sum()
        if nulls > 0:
            df["TotalCharges"] = df["TotalCharges"].fillna(0)
            logger.info(f"Filled {nulls} TotalCharges nulls with 0")
    return df


def encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Churn Yes/No to binary 1/0."""
    if "Churn" in df.columns and df["Churn"].dtype == object:
        df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
        logger.info("Encoded Churn: Yes=1, No=0")
    return df


def fix_senior_citizen(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure SeniorCitizen is integer."""
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    if removed > 0:
        logger.info(f"Removed {removed} duplicate rows")
    return df


def validate_ranges(df: pd.DataFrame) -> pd.DataFrame:
    """Clip out-of-range values."""
    if "tenure" in df.columns:
        df["tenure"] = df["tenure"].clip(lower=0)
    if "MonthlyCharges" in df.columns:
        df["MonthlyCharges"] = df["MonthlyCharges"].clip(lower=0)
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = df["TotalCharges"].clip(lower=0)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Run complete cleaning pipeline."""
    df = df.copy()
    df = drop_customer_id(df)
    df = fix_total_charges(df)
    df = encode_target(df)
    df = fix_senior_citizen(df)
    df = remove_duplicates(df)
    df = validate_ranges(df)
    remaining = df.isnull().sum().sum()
    logger.info(f"Cleaning complete. Shape: {df.shape}. Remaining nulls: {remaining}")
    return df
