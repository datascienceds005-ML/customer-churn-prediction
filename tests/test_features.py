import pytest
import sys
sys.path.insert(0, ".")
from src.features.engineer import (
    add_service_count, add_addon_count, add_clv,
    add_contract_risk, add_loyalty_score, engineer_features
)


def test_service_count(sample_df):
    result = add_service_count(sample_df)
    assert "ServiceCount" in result.columns
    assert result["ServiceCount"].between(0, 7).all()


def test_addon_count(sample_df):
    result = add_addon_count(sample_df)
    assert "AddOnCount" in result.columns
    assert result["AddOnCount"].between(0, 4).all()


def test_clv(sample_df):
    result = add_clv(sample_df)
    assert "CLV" in result.columns
    assert (result["CLV"] >= 0).all()


def test_contract_risk(sample_df):
    result = add_contract_risk(sample_df)
    assert "ContractRisk" in result.columns
    assert result["ContractRisk"].isin([1, 2, 3]).all()


def test_loyalty_score(sample_df):
    result = add_loyalty_score(sample_df)
    assert "LoyaltyScore" in result.columns
    assert result["LoyaltyScore"].isin([1, 2, 3, 4]).all()


def test_engineer_features_complete(sample_df):
    result = engineer_features(sample_df)
    expected = ["ServiceCount","AddOnCount","CLV","ContractRisk","LoyaltyScore"]
    for col in expected:
        assert col in result.columns
