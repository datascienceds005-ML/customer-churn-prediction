import pytest
import pandas as pd
import numpy as np
import sys
sys.path.insert(0, ".")
from src.data.clean import (
    fix_total_charges, encode_target, remove_duplicates, clean_data
)


def test_fix_total_charges():
    df = pd.DataFrame({"TotalCharges": ["100.5", " ", "200.0", "50.0"]})
    result = fix_total_charges(df)
    assert result["TotalCharges"].dtype in [float, np.float64]
    assert result["TotalCharges"].isnull().sum() == 0


def test_encode_target():
    df = pd.DataFrame({"Churn": ["Yes", "No", "Yes", "No"]})
    result = encode_target(df)
    assert set(result["Churn"].unique()).issubset({0, 1})
    assert result["Churn"].sum() == 2


def test_remove_duplicates():
    df = pd.DataFrame({"A": [1,1,2], "B": ["x","x","y"], "Churn": [0,0,1]})
    result = remove_duplicates(df)
    assert len(result) == 2


def test_clean_data_shape(sample_df):
    df = sample_df.copy()
    df.insert(0, "customerID", [f"ID{i}" for i in range(len(df))])
    df["Churn"] = df["Churn"].map({1: "Yes", 0: "No"})
    result = clean_data(df)
    assert "customerID" not in result.columns
    assert result["Churn"].dtype in [int, np.int64]
    assert result.isnull().sum().sum() == 0


def test_clean_data_no_nulls(sample_df):
    result = clean_data(sample_df)
    assert result.isnull().sum().sum() == 0
