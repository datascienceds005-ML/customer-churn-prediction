import pytest
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, ".")
from src.models.train import (
    get_feature_types, build_preprocessor,
    build_pipelines, compute_metrics
)


def test_get_feature_types(sample_df):
    num, cat = get_feature_types(sample_df, target="Churn")
    assert "tenure" in num
    assert "gender" in cat
    assert "Churn" not in num
    assert "Churn" not in cat


def test_build_preprocessor(sample_df):
    num, cat = get_feature_types(sample_df, "Churn")
    pre = build_preprocessor(num, cat)
    X = sample_df.drop("Churn", axis=1)
    X_t = pre.fit_transform(X)
    assert X_t.shape[0] == len(sample_df)
    assert not np.isnan(X_t).any()


def test_logistic_pipeline_fits(sample_df):
    num, cat = get_feature_types(sample_df, "Churn")
    pipelines = build_pipelines(num, cat)
    pipe = pipelines["LogisticRegression"]
    X = sample_df.drop("Churn", axis=1)
    y = sample_df["Churn"]
    pipe.fit(X, y)
    preds = pipe.predict(X)
    assert len(preds) == len(y)
    assert set(preds).issubset({0, 1})


def test_random_forest_pipeline_fits(sample_df):
    num, cat = get_feature_types(sample_df, "Churn")
    pipelines = build_pipelines(num, cat)
    pipe = pipelines["RandomForest"]
    X = sample_df.drop("Churn", axis=1)
    y = sample_df["Churn"]
    pipe.fit(X, y)
    probs = pipe.predict_proba(X)[:, 1]
    assert len(probs) == len(y)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_compute_metrics():
    y_true = np.array([1,0,1,0,1,0,1,1,0,0])
    y_pred = np.array([1,0,1,0,0,0,1,1,0,1])
    y_prob = np.array([0.9,0.1,0.8,0.2,0.4,0.3,0.7,0.85,0.15,0.6])
    m = compute_metrics(y_true, y_pred, y_prob)
    assert 0 <= m["Accuracy"] <= 1
    assert 0 <= m["ROC_AUC"] <= 1
    assert 0 <= m["F1"] <= 1
