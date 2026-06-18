"""
SHAP Explainability module.
Global and local explanations for churn predictions.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
import joblib
import os
import logging

logger = logging.getLogger(__name__)


def get_shap_explainer(model_pipeline, X_sample: pd.DataFrame):
    """Create appropriate SHAP explainer based on model type."""
    model = model_pipeline.named_steps["model"]
    preprocessor = model_pipeline.named_steps["preprocessor"]
    X_transformed = preprocessor.transform(X_sample)

    model_type = type(model).__name__
    logger.info(f"Creating SHAP explainer for {model_type}")

    if model_type in ["XGBClassifier", "GradientBoostingClassifier", "RandomForestClassifier"]:
        explainer = shap.TreeExplainer(model)
    else:
        explainer = shap.LinearExplainer(model, X_transformed, feature_perturbation="interventional")

    return explainer, X_transformed


def get_feature_names(model_pipeline, X: pd.DataFrame) -> list:
    """Extract feature names after preprocessing."""
    preprocessor = model_pipeline.named_steps["preprocessor"]
    try:
        num_features = preprocessor.transformers_[0][2]
        cat_encoder  = preprocessor.transformers_[1][1].named_steps["encoder"]
        cat_features_raw = preprocessor.transformers_[1][2]
        cat_features = list(cat_encoder.get_feature_names_out(cat_features_raw))
        return list(num_features) + cat_features
    except Exception:
        return [f"feature_{i}" for i in range(preprocessor.transform(X).shape[1])]


def compute_shap_values(model_pipeline, X: pd.DataFrame):
    """Compute SHAP values for dataset."""
    explainer, X_transformed = get_shap_explainer(model_pipeline, X)
    shap_values = explainer.shap_values(X_transformed)
    # For binary classifiers, take positive class
    if isinstance(shap_values, list) and len(shap_values) == 2:
        shap_values = shap_values[1]
    return shap_values, X_transformed, explainer


def plot_shap_summary(model_pipeline, X: pd.DataFrame,
                      save_path: str = "reports/figures/shap_summary.png",
                      max_display: int = 15):
    """Global SHAP summary (beeswarm) plot."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    shap_values, X_t, _ = compute_shap_values(model_pipeline, X)
    feature_names = get_feature_names(model_pipeline, X)

    plt.figure(figsize=(10, 8))
    shap.summary_plot(
        shap_values, X_t,
        feature_names=feature_names,
        max_display=max_display,
        show=False,
        plot_size=None,
    )
    plt.title("SHAP Feature Importance — Churn Prediction", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved SHAP summary: {save_path}")


def plot_shap_bar(model_pipeline, X: pd.DataFrame,
                  save_path: str = "reports/figures/shap_bar.png",
                  max_display: int = 15):
    """Global feature importance bar chart."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    shap_values, X_t, _ = compute_shap_values(model_pipeline, X)
    feature_names = get_feature_names(model_pipeline, X)

    mean_abs = np.abs(shap_values).mean(axis=0)
    feat_imp = pd.Series(mean_abs, index=feature_names).sort_values(ascending=False)
    top = feat_imp.head(max_display).sort_values()

    fig, ax = plt.subplots(figsize=(9, 7))
    bars = ax.barh(top.index, top.values,
                   color=plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top))))
    ax.set_xlabel("Mean |SHAP Value|", fontsize=11)
    ax.set_title("Top Features Driving Churn Prediction", fontsize=13, fontweight="bold")
    for bar, val in zip(bars, top.values):
        ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved SHAP bar: {save_path}")


def get_local_shap(model_pipeline, customer_df: pd.DataFrame,
                   idx: int = 0) -> dict:
    """Get SHAP values for a single customer prediction."""
    shap_values, X_t, explainer = compute_shap_values(model_pipeline, customer_df)
    feature_names = get_feature_names(model_pipeline, customer_df)

    if len(shap_values.shape) == 1:
        vals = shap_values
    else:
        vals = shap_values[idx]

    feat_shap = pd.Series(vals, index=feature_names).sort_values(key=abs, ascending=False)
    return {
        "feature_names": feature_names,
        "shap_values": vals.tolist(),
        "top_positive":  feat_shap[feat_shap > 0].head(5).to_dict(),
        "top_negative":  feat_shap[feat_shap < 0].head(5).to_dict(),
        "expected_value": float(explainer.expected_value
                                if not isinstance(explainer.expected_value, list)
                                else explainer.expected_value[1]),
    }
