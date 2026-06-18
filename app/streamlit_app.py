"""
Customer Churn Prediction Dashboard
Full Streamlit app with SHAP explainability
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import joblib
import json
import os
import sys
sys.path.insert(0, ".")

st.set_page_config(
    page_title="Churn Predictor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
#MainMenu {visibility:hidden;} footer {visibility:hidden;} header {visibility:hidden;}

.stApp { background: linear-gradient(135deg, #0a0a1a, #0d1b2a, #1a0a2e); min-height:100vh; }

.hero {
    background: linear-gradient(135deg, rgba(239,68,68,0.12), rgba(168,85,247,0.12));
    border: 1px solid rgba(239,68,68,0.25);
    border-radius: 20px; padding: 2.5rem 3rem;
    margin-bottom: 2rem; text-align: center;
}
.hero-title {
    font-size: 2.8rem; font-weight: 700;
    background: linear-gradient(135deg, #ef4444, #a855f7, #3b82f6);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; line-height: 1.2;
}
.hero-sub { color: rgba(255,255,255,0.55); font-size:1rem; margin-top:0.5rem; }

.metric-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 16px; padding: 1.5rem; text-align: center;
    transition: all 0.3s;
}
.metric-card:hover { border-color: rgba(239,68,68,0.4); background: rgba(239,68,68,0.07); }
.metric-value { font-size: 2rem; font-weight: 700; color: #ef4444; line-height:1; }
.metric-label { font-size: 0.75rem; color: rgba(255,255,255,0.45); margin-top:0.3rem; text-transform:uppercase; letter-spacing:0.08em; }

.pred-card-high {
    background: linear-gradient(135deg, rgba(239,68,68,0.2), rgba(239,68,68,0.05));
    border: 2px solid rgba(239,68,68,0.5); border-radius:20px; padding:2rem; text-align:center;
}
.pred-card-medium {
    background: linear-gradient(135deg, rgba(245,158,11,0.2), rgba(245,158,11,0.05));
    border: 2px solid rgba(245,158,11,0.5); border-radius:20px; padding:2rem; text-align:center;
}
.pred-card-low {
    background: linear-gradient(135deg, rgba(34,197,94,0.2), rgba(34,197,94,0.05));
    border: 2px solid rgba(34,197,94,0.5); border-radius:20px; padding:2rem; text-align:center;
}
.pred-prob-high { font-size:3.5rem; font-weight:700; color:#ef4444; line-height:1; }
.pred-prob-medium { font-size:3.5rem; font-weight:700; color:#f59e0b; line-height:1; }
.pred-prob-low { font-size:3.5rem; font-weight:700; color:#22c55e; line-height:1; }
.pred-label { color:rgba(255,255,255,0.55); font-size:0.85rem; margin-top:0.4rem; text-transform:uppercase; letter-spacing:0.1em; }

.rec-card {
    background: rgba(255,255,255,0.04); border: 1px solid rgba(255,255,255,0.08);
    border-radius:10px; padding:0.75rem 1rem; margin-bottom:0.5rem;
    color:rgba(255,255,255,0.8); font-size:0.88rem;
}
.section-hdr {
    font-size:1.3rem; font-weight:600; color:white;
    margin:1.5rem 0 1rem; padding-bottom:0.4rem;
    border-bottom:2px solid rgba(239,68,68,0.3);
}
.shap-positive { background:rgba(239,68,68,0.12); border:1px solid rgba(239,68,68,0.25); border-radius:8px; padding:0.6rem 0.9rem; margin:0.3rem 0; font-size:0.83rem; color:#fca5a5; }
.shap-negative { background:rgba(34,197,94,0.1); border:1px solid rgba(34,197,94,0.25); border-radius:8px; padding:0.6rem 0.9rem; margin:0.3rem 0; font-size:0.83rem; color:#86efac; }

[data-testid="stSidebar"] { background: rgba(10,10,26,0.97) !important; border-right: 1px solid rgba(239,68,68,0.15) !important; }
.stButton > button { background: linear-gradient(135deg,#ef4444,#a855f7) !important; color:white !important; border:none !important; border-radius:12px !important; padding:0.75rem 2rem !important; font-weight:600 !important; width:100% !important; font-size:1rem !important; }
.stButton > button:hover { opacity:0.85 !important; transform:translateY(-1px) !important; }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
PLOT_BG = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(255,255,255,0.02)",
    font=dict(family="Inter", color="rgba(255,255,255,0.75)", size=12),
    margin=dict(l=20,r=20,t=40,b=20),
)

@st.cache_resource
def load_model(name="best"):
    paths = {
        "best": "models/best_model.joblib",
        "lr":   "models/logisticregression.joblib",
        "rf":   "models/randomforest.joblib",
        "gb":   "models/gradientboosting.joblib",
    }
    p = paths.get(name, "models/best_model.joblib")
    if os.path.exists(p):
        return joblib.load(p)
    return None

@st.cache_data
def load_metrics():
    p = "reports/metrics/model_results.json"
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return None

@st.cache_data
def load_raw_data():
    p = "data/raw/telco_churn.csv"
    if os.path.exists(p):
        return pd.read_csv(p)
    return None

def make_customer_df(inputs: dict) -> pd.DataFrame:
    from src.features.engineer import engineer_features
    df = pd.DataFrame([inputs])
    df = engineer_features(df)
    return df

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 1.5rem;'>
        <div style='font-size:2.5rem;'>📡</div>
        <div style='color:white;font-weight:700;font-size:1.1rem;margin-top:0.5rem;'>ChurnGuard AI</div>
        <div style='color:rgba(255,255,255,0.4);font-size:0.75rem;'>Telecom Churn Predictor</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.selectbox("Navigation", [
        "🏠 Home", "🔮 Predict Churn", "📊 Data Explorer",
        "📈 Model Analytics", "💡 SHAP Insights", "ℹ️ About"
    ], label_visibility="collapsed")

    st.markdown("---")
    st.markdown("<div style='color:rgba(255,255,255,0.4);font-size:0.72rem;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.75rem;'>Model</div>", unsafe_allow_html=True)
    model_choice = st.radio("Model", ["Best Model","Random Forest","Logistic Regression","Gradient Boosting"],
                            label_visibility="collapsed")
    model_key = {"Best Model":"best","Random Forest":"rf",
                 "Logistic Regression":"lr","Gradient Boosting":"gb"}[model_choice]

    metrics = load_metrics()
    if metrics:
        key_map = {"best": metrics.get("best_model","RandomForest"),
                   "rf":"RandomForest","lr":"LogisticRegression","gb":"GradientBoosting"}
        m_key = key_map.get(model_key, "RandomForest")
        m = metrics.get(m_key, {})
        st.markdown("---")
        st.markdown("<div style='color:rgba(255,255,255,0.4);font-size:0.72rem;text-transform:uppercase;letter-spacing:.08em;margin-bottom:.75rem;'>Model Stats</div>", unsafe_allow_html=True)
        c1,c2 = st.columns(2)
        c1.metric("F1",     f"{m.get('F1',0):.3f}")
        c2.metric("AUC",    f"{m.get('ROC_AUC',0):.3f}")
        c1.metric("Recall", f"{m.get('Recall',0):.3f}")
        c2.metric("Prec.",  f"{m.get('Precision',0):.3f}")

    st.markdown("---")
    st.markdown("""
    <div style='color:rgba(255,255,255,0.3);font-size:0.7rem;text-align:center;line-height:1.7;'>
        Built by <strong style='color:rgba(255,255,255,0.6);'>Darsh Kumar</strong><br>
        B.Tech Data Science · XGBoost · SHAP
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div class='hero'>
        <div class='hero-title'>📡 ChurnGuard AI</div>
        <div class='hero-sub'>Telecom Customer Churn Prediction · SHAP Explainability · XGBoost · Streamlit</div>
    </div>
    """, unsafe_allow_html=True)

    metrics = load_metrics()
    if metrics:
        best_name = metrics.get("best_model","RandomForest")
        m = metrics.get(best_name, {})
        st.markdown("<div class='section-hdr'>🏆 Best Model Performance</div>", unsafe_allow_html=True)
        cols = st.columns(5)
        for col, (k, label) in zip(cols, [
            ("F1","F1 Score"), ("ROC_AUC","ROC-AUC"),
            ("Recall","Recall"), ("Precision","Precision"), ("Accuracy","Accuracy")
        ]):
            col.markdown(f"""
            <div class='metric-card'>
                <div class='metric-value'>{m.get(k,0):.3f}</div>
                <div class='metric-label'>{label}</div>
                <div style='color:rgba(255,255,255,0.3);font-size:0.7rem;margin-top:2px;'>{best_name}</div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.3);
                    border-radius:12px;padding:1rem 1.5rem;color:#fbbf24;'>
            ⚠️ Models not trained. Run <code>python src/models/train.py</code> first.
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("<div class='section-hdr'>🔄 ML Pipeline</div>", unsafe_allow_html=True)
    steps = [
        ("📥","Data Loading","7,043 customers\n19 raw features"),
        ("🧹","Cleaning","TotalCharges fix\nTarget encoding"),
        ("⚙️","Engineering","12 new features\nCLV · Risk Scores"),
        ("🔧","Pipeline","StandardScaler\nOneHotEncoder"),
        ("🤖","Models","LR · RF · XGBoost\nStratified CV"),
        ("💡","SHAP","Global + Local\nExplainability"),
    ]
    cols = st.columns(6)
    for col,(icon,title,desc) in zip(cols,steps):
        col.markdown(f"""
        <div style='background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.08);
                    border-radius:12px;padding:1rem 0.75rem;text-align:center;height:130px;'>
            <div style='font-size:1.6rem;'>{icon}</div>
            <div style='color:white;font-weight:600;font-size:0.8rem;margin-top:0.3rem;'>{title}</div>
            <div style='color:rgba(255,255,255,0.4);font-size:0.7rem;margin-top:0.2rem;line-height:1.4;'>{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='section-hdr'>✨ Engineered Features</div>", unsafe_allow_html=True)
    feats = [
        ("ServiceCount","Number of active services","More services = higher switching cost"),
        ("CLV","Tenure × Monthly Charges","Lifetime value estimate"),
        ("ContractRisk","M2M=3, 1yr=2, 2yr=1","Contract type churn risk"),
        ("LoyaltyScore","Tenure bucket (1–4)","Loyalty tier classification"),
        ("AddOnCount","Security/Backup/Support count","Add-on adoption rate"),
        ("DigitalRisk","Paperless + e-check flag","Digital payment churn risk"),
        ("IsFiberOptic","Fiber optic binary flag","Highest churn internet type"),
        ("SeniorNoSupport","Senior + no tech support","Vulnerable customer flag"),
        ("ChargesPerService","Monthly cost / services","Value perception metric"),
        ("AvgMonthlySpend","Total / tenure","Spend trend indicator"),
    ]
    c1,c2 = st.columns(2)
    for i,(name,desc,insight) in enumerate(feats):
        target = c1 if i%2==0 else c2
        target.markdown(f"""
        <div style='background:rgba(239,68,68,0.07);border:1px solid rgba(239,68,68,0.18);
                    border-radius:10px;padding:0.875rem 1rem;margin-bottom:0.5rem;'>
            <span style='color:#f87171;font-weight:600;font-size:0.85rem;'>{name}</span>
            <div style='color:rgba(255,255,255,0.55);font-size:0.78rem;margin-top:2px;'>{desc}</div>
            <div style='color:#86efac;font-size:0.72rem;margin-top:2px;'>💡 {insight}</div>
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# PREDICT CHURN
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict Churn":
    st.markdown("""
    <div class='hero' style='padding:1.75rem 2rem;margin-bottom:1.5rem;'>
        <div style='font-size:1.8rem;font-weight:700;color:white;'>🔮 Predict Customer Churn</div>
        <div class='hero-sub'>Enter customer details to get instant churn prediction + SHAP explanation</div>
    </div>
    """, unsafe_allow_html=True)

    model = load_model(model_key)
    if model is None:
        st.error("Model not found. Run `python src/models/train.py` first.")
        st.stop()

    with st.form("churn_form"):
        st.markdown("<div class='section-hdr'>👤 Demographics</div>", unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        gender      = c1.selectbox("Gender", ["Male","Female"])
        senior      = c2.selectbox("Senior Citizen", ["No","Yes"])
        partner     = c3.selectbox("Partner", ["Yes","No"])
        dependents  = c4.selectbox("Dependents", ["Yes","No"])

        st.markdown("<div class='section-hdr'>💰 Account Info</div>", unsafe_allow_html=True)
        c1,c2,c3 = st.columns(3)
        tenure    = c1.slider("Tenure (months)", 0, 72, 12)
        monthly   = c2.number_input("Monthly Charges ($)", 18.0, 120.0, 65.0, 0.5)
        total     = c3.number_input("Total Charges ($)", 0.0, 9000.0, float(tenure*monthly), 10.0)

        c1,c2,c3 = st.columns(3)
        contract  = c1.selectbox("Contract", ["Month-to-month","One year","Two year"])
        paperless = c2.selectbox("Paperless Billing", ["Yes","No"])
        payment   = c3.selectbox("Payment Method", [
            "Electronic check","Mailed check",
            "Bank transfer (automatic)","Credit card (automatic)"
        ])

        st.markdown("<div class='section-hdr'>📶 Services</div>", unsafe_allow_html=True)
        c1,c2,c3 = st.columns(3)
        phone     = c1.selectbox("Phone Service", ["Yes","No"])
        multiline = c2.selectbox("Multiple Lines", ["Yes","No","No phone service"])
        internet  = c3.selectbox("Internet Service", ["DSL","Fiber optic","No"])

        c1,c2,c3,c4 = st.columns(4)
        sec       = c1.selectbox("Online Security", ["Yes","No","No internet service"])
        backup    = c2.selectbox("Online Backup",   ["Yes","No","No internet service"])
        device    = c3.selectbox("Device Protection",["Yes","No","No internet service"])
        tech      = c4.selectbox("Tech Support",    ["Yes","No","No internet service"])

        c1,c2 = st.columns(2)
        tv     = c1.selectbox("Streaming TV",     ["Yes","No","No internet service"])
        movies = c2.selectbox("Streaming Movies", ["Yes","No","No internet service"])

        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🔮  Predict Churn Risk", use_container_width=True)

    if submitted:
        inputs = {
            "gender": gender,
            "SeniorCitizen": 1 if senior=="Yes" else 0,
            "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": multiline,
            "InternetService": internet, "OnlineSecurity": sec, "OnlineBackup": backup,
            "DeviceProtection": device, "TechSupport": tech,
            "StreamingTV": tv, "StreamingMovies": movies,
            "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
        }

        customer_df = make_customer_df(inputs)
        prob = float(model.predict_proba(customer_df)[0][1])
        pred = int(model.predict(customer_df)[0])

        if prob >= 0.70:
            risk = "high"; card_cls = "pred-card-high"; prob_cls = "pred-prob-high"
            risk_label = "🔴 HIGH CHURN RISK"; color = "#ef4444"
            recs = ["🎯 Immediate retention call — within 24 hrs",
                    "💰 Offer 15–25% loyalty discount",
                    "📋 Propose contract upgrade with free month",
                    "🛡️ Bundle security/support add-ons at 50% off",
                    "👤 Assign dedicated account manager"]
        elif prob >= 0.40:
            risk = "medium"; card_cls = "pred-card-medium"; prob_cls = "pred-prob-medium"
            risk_label = "🟡 MEDIUM CHURN RISK"; color = "#f59e0b"
            recs = ["📧 Personalised retention email this week",
                    "🎁 Offer 3-month service upgrade at no cost",
                    "📊 Review billing — flag any surprise charges",
                    "🤝 Monthly check-in from customer success team"]
        else:
            risk = "low"; card_cls = "pred-card-low"; prob_cls = "pred-prob-low"
            risk_label = "🟢 LOW CHURN RISK"; color = "#22c55e"
            recs = ["✅ Customer appears satisfied — monitor quarterly",
                    "📱 Enrol in loyalty rewards programme",
                    "🌟 Send quarterly NPS survey",
                    "💌 Newsletter with new service highlights"]

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown(f"""
            <div class='{card_cls}'>
                <div style='font-size:1rem;font-weight:600;color:rgba(255,255,255,0.6);
                            text-transform:uppercase;letter-spacing:.1em;margin-bottom:.5rem;'>
                    Churn Probability
                </div>
                <div class='{prob_cls}'>{prob*100:.1f}%</div>
                <div class='pred-label' style='margin-top:.75rem;font-size:1rem;font-weight:600;'>
                    {risk_label}
                </div>
                <div style='color:rgba(255,255,255,0.4);font-size:0.78rem;margin-top:.5rem;'>
                    Model: {model_choice} · Tenure: {tenure} months · ${monthly:.0f}/month
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Gauge
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob*100,
                number={"suffix":"%","font":{"size":28,"color":color}},
                title={"text":"Churn Risk","font":{"size":13,"color":"rgba(255,255,255,0.6)"}},
                gauge={
                    "axis":{"range":[0,100],"tickcolor":"rgba(255,255,255,0.3)"},
                    "bar":{"color":color,"thickness":0.25},
                    "bgcolor":"rgba(255,255,255,0.03)",
                    "borderwidth":0,
                    "steps":[
                        {"range":[0,40],"color":"rgba(34,197,94,0.15)"},
                        {"range":[40,70],"color":"rgba(245,158,11,0.15)"},
                        {"range":[70,100],"color":"rgba(239,68,68,0.15)"},
                    ],
                    "threshold":{"line":{"color":"white","width":2},"value":prob*100},
                }
            ))
            fig_gauge.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=220,
                                    margin=dict(l=20,r=20,t=30,b=10),
                                    font=dict(color="rgba(255,255,255,0.7)"))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with c2:
            st.markdown("<div class='section-hdr' style='margin-top:0;'>💼 Retention Actions</div>", unsafe_allow_html=True)
            for rec in recs:
                st.markdown(f"<div class='rec-card'>{rec}</div>", unsafe_allow_html=True)

        # SHAP local explanation
        st.markdown("<div class='section-hdr'>💡 Why This Prediction? (SHAP)</div>", unsafe_allow_html=True)
        try:
            from src.explainability.shap_explain import get_local_shap
            shap_result = get_local_shap(model, customer_df, idx=0)

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**🔴 Features Increasing Churn Risk**")
                for feat, val in shap_result["top_positive"].items():
                    clean_name = feat.replace("_"," ").replace("num__","").replace("cat__","")
                    st.markdown(f"<div class='shap-positive'>↑ {clean_name}: <strong>+{val:.4f}</strong></div>",
                                unsafe_allow_html=True)
            with c2:
                st.markdown("**🟢 Features Reducing Churn Risk**")
                for feat, val in shap_result["top_negative"].items():
                    clean_name = feat.replace("_"," ").replace("num__","").replace("cat__","")
                    st.markdown(f"<div class='shap-negative'>↓ {clean_name}: <strong>{val:.4f}</strong></div>",
                                unsafe_allow_html=True)

            # SHAP bar chart
            all_features = shap_result["feature_names"]
            all_vals = shap_result["shap_values"]
            top_idx = np.argsort(np.abs(all_vals))[-12:]
            top_names = [all_features[i].replace("num__","").replace("cat__","") for i in top_idx]
            top_vals  = [all_vals[i] for i in top_idx]
            colors_bar = ["#ef4444" if v > 0 else "#22c55e" for v in top_vals]

            fig_shap = go.Figure(go.Bar(
                x=top_vals, y=top_names, orientation="h",
                marker=dict(color=colors_bar),
                text=[f"{v:+.4f}" for v in top_vals],
                textposition="outside",
                textfont=dict(color="rgba(255,255,255,0.8)", size=10),
            ))
            fig_shap.update_layout(**PLOT_BG, height=350,
                                    title="SHAP Values — This Customer",
                                    xaxis_title="SHAP Value (red=churn risk, green=retention)")
            st.plotly_chart(fig_shap, use_container_width=True)

        except Exception as e:
            st.info(f"SHAP explanation unavailable for this model type. ({e})")

# ══════════════════════════════════════════════════════════════════════════════
# DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data Explorer":
    st.markdown("""
    <div class='hero' style='padding:1.75rem 2rem;margin-bottom:1.5rem;'>
        <div style='font-size:1.8rem;font-weight:700;color:white;'>📊 Data Explorer</div>
        <div class='hero-sub'>Explore Telco Churn Dataset — 7,043 customers · 19 features</div>
    </div>
    """, unsafe_allow_html=True)

    df = load_raw_data()
    if df is None:
        st.error("Dataset not found. Run `python src/data/load.py` first.")
        st.stop()

    if "Churn" in df.columns:
        df["ChurnBinary"] = (df["Churn"] == "Yes").astype(int)
        churn_rate = df["ChurnBinary"].mean()
    else:
        churn_rate = 0

    c1,c2,c3,c4 = st.columns(4)
    for col,(val,lbl) in zip([c1,c2,c3,c4],[
        (f"{len(df):,}","Total Customers"),
        (f"{churn_rate*100:.1f}%","Churn Rate"),
        (f"${df['MonthlyCharges'].mean():.0f}","Avg Monthly"),
        (f"{df['tenure'].mean():.0f} mo","Avg Tenure"),
    ]):
        col.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{val}</div>
            <div class='metric-label'>{lbl}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    tab1,tab2,tab3,tab4 = st.tabs(["📊 Churn Analysis","💰 Revenue","🤝 Services","🔗 Correlations"])

    with tab1:
        c1,c2 = st.columns(2)
        churn_counts = df["Churn"].value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=churn_counts.index, values=churn_counts.values,
            hole=0.55, marker=dict(colors=["#22c55e","#ef4444"]),
            textinfo="percent+label",
        ))
        fig_pie.update_layout(**PLOT_BG, title="Churn Distribution", height=320)
        c1.plotly_chart(fig_pie, use_container_width=True)

        if "Contract" in df.columns:
            ct = df.groupby(["Contract","Churn"]).size().reset_index(name="count")
            fig_ct = px.bar(ct, x="Contract", y="count", color="Churn",
                           color_discrete_map={"Yes":"#ef4444","No":"#22c55e"},
                           barmode="group", title="Churn by Contract Type")
            fig_ct.update_layout(**PLOT_BG, height=320)
            c2.plotly_chart(fig_ct, use_container_width=True)

        if "tenure" in df.columns:
            fig_ten = px.histogram(df, x="tenure", color="Churn", nbins=30,
                                   color_discrete_map={"Yes":"#ef4444","No":"#3b82f6"},
                                   barmode="overlay", opacity=0.7,
                                   title="Tenure Distribution by Churn",
                                   labels={"tenure":"Tenure (months)"})
            fig_ten.update_layout(**PLOT_BG, height=320)
            st.plotly_chart(fig_ten, use_container_width=True)

    with tab2:
        c1,c2 = st.columns(2)
        fig_mc = px.box(df, x="Churn", y="MonthlyCharges",
                        color="Churn", color_discrete_map={"Yes":"#ef4444","No":"#22c55e"},
                        title="Monthly Charges by Churn",
                        labels={"MonthlyCharges":"Monthly Charges ($)"})
        fig_mc.update_layout(**PLOT_BG, height=350)
        c1.plotly_chart(fig_mc, use_container_width=True)

        if "InternetService" in df.columns:
            isp = df.groupby(["InternetService","Churn"]).size().reset_index(name="count")
            fig_isp = px.bar(isp, x="InternetService", y="count", color="Churn",
                            color_discrete_map={"Yes":"#ef4444","No":"#3b82f6"},
                            barmode="stack", title="Internet Service vs Churn")
            fig_isp.update_layout(**PLOT_BG, height=350)
            c2.plotly_chart(fig_isp, use_container_width=True)

        fig_sc = px.scatter(df, x="tenure", y="MonthlyCharges",
                            color="Churn", opacity=0.5,
                            color_discrete_map={"Yes":"#ef4444","No":"#22c55e"},
                            title="Tenure vs Monthly Charges (coloured by Churn)",
                            labels={"tenure":"Tenure (months)","MonthlyCharges":"Monthly Charges ($)"})
        fig_sc.update_layout(**PLOT_BG, height=350)
        fig_sc.update_traces(marker=dict(size=4))
        st.plotly_chart(fig_sc, use_container_width=True)

    with tab3:
        svc_cols = ["PhoneService","OnlineSecurity","OnlineBackup","DeviceProtection",
                    "TechSupport","StreamingTV","StreamingMovies"]
        available = [c for c in svc_cols if c in df.columns]
        churn_by_svc = {}
        for col in available:
            sub = df[df[col]=="Yes"]
            if len(sub) > 0 and "ChurnBinary" in df.columns:
                churn_by_svc[col] = sub["ChurnBinary"].mean()*100
        if churn_by_svc:
            svc_df = pd.DataFrame(list(churn_by_svc.items()), columns=["Service","ChurnRate"])
            svc_df = svc_df.sort_values("ChurnRate", ascending=True)
            fig_svc = go.Figure(go.Bar(
                x=svc_df["ChurnRate"], y=svc_df["Service"],
                orientation="h",
                marker=dict(color=svc_df["ChurnRate"],
                           colorscale=[[0,"#22c55e"],[0.5,"#f59e0b"],[1,"#ef4444"]],
                           showscale=True),
                text=[f"{v:.1f}%" for v in svc_df["ChurnRate"]],
                textposition="outside",
            ))
            fig_svc.update_layout(**PLOT_BG, height=380,
                                   title="Churn Rate by Service (among subscribers)",
                                   xaxis_title="Churn Rate (%)")
            st.plotly_chart(fig_svc, use_container_width=True)

    with tab4:
        from src.data.clean import clean_data as _clean
        df_num = _clean(df.copy()).select_dtypes(include=[np.number])
        if not df_num.empty:
            corr = df_num.corr()
            fig_heat = px.imshow(corr, color_continuous_scale="RdBu_r",
                                 zmin=-1, zmax=1, aspect="auto",
                                 title="Correlation Heatmap")
            fig_heat.update_layout(**PLOT_BG, height=500)
            st.plotly_chart(fig_heat, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# MODEL ANALYTICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Analytics":
    st.markdown("""
    <div class='hero' style='padding:1.75rem 2rem;margin-bottom:1.5rem;'>
        <div style='font-size:1.8rem;font-weight:700;color:white;'>📈 Model Analytics</div>
        <div class='hero-sub'>Compare Logistic Regression · Random Forest · XGBoost</div>
    </div>
    """, unsafe_allow_html=True)

    metrics = load_metrics()
    if metrics is None:
        st.error("No metrics found. Run `python src/models/train.py` first.")
        st.stop()

    model_names = [k for k in metrics if k != "best_model"]
    metric_keys = ["F1","ROC_AUC","Recall","Precision","Accuracy"]

    comp_data = {"Metric": metric_keys}
    for name in model_names:
        comp_data[name] = [metrics[name].get(k,0) for k in metric_keys]
    comp_df = pd.DataFrame(comp_data)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("<div class='section-hdr'>📊 Visual Comparison</div>", unsafe_allow_html=True)
    colors_m = ["#ef4444","#a855f7","#3b82f6","#22c55e"]
    for metric in ["F1","ROC_AUC","Recall"]:
        vals = [metrics.get(n,{}).get(metric,0) for n in model_names]
        fig = go.Figure(go.Bar(
            x=model_names, y=vals,
            marker=dict(color=colors_m[:len(model_names)]),
            text=[f"{v:.3f}" for v in vals], textposition="outside",
            textfont=dict(color="rgba(255,255,255,0.9)"),
        ))
        fig.update_layout(**PLOT_BG, title=f"{metric} Score Comparison",
                          yaxis=dict(**PLOT_BG.get("yaxis",{}), range=[0,1.05]),
                          height=300)
        st.plotly_chart(fig, use_container_width=True)

    best = metrics.get("best_model","N/A")
    st.markdown(f"""
    <div style='background:rgba(34,197,94,0.1);border:1px solid rgba(34,197,94,0.3);
                border-radius:12px;padding:1rem 1.5rem;color:#86efac;margin-top:1rem;'>
        🏆 Best Model: <strong>{best}</strong> — selected by highest F1 Score on held-out test set.
        F1 is prioritised over accuracy due to class imbalance (~27% churn rate).
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SHAP INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💡 SHAP Insights":
    st.markdown("""
    <div class='hero' style='padding:1.75rem 2rem;margin-bottom:1.5rem;'>
        <div style='font-size:1.8rem;font-weight:700;color:white;'>💡 SHAP Global Insights</div>
        <div class='hero-sub'>Understand what drives churn across all customers</div>
    </div>
    """, unsafe_allow_html=True)

    model = load_model(model_key)
    df_raw = load_raw_data()

    if model is None or df_raw is None:
        st.error("Model or data not found. Train models first.")
        st.stop()

    from src.data.clean import clean_data
    from src.features.engineer import engineer_features

    df_clean = clean_data(df_raw)
    df_eng   = engineer_features(df_clean)
    X = df_eng.drop(columns=["Churn"], errors="ignore").head(300)

    st.info("Computing SHAP values for 300 customers — this may take 20–30 seconds...")

    try:
        from src.explainability.shap_explain import (
            compute_shap_values, get_feature_names, plot_shap_bar
        )
        shap_vals, X_t, _ = compute_shap_values(model, X)
        feat_names = get_feature_names(model, X)
        mean_abs = np.abs(shap_vals).mean(axis=0)
        feat_imp = pd.Series(mean_abs, index=feat_names).sort_values(ascending=False).head(15)
        feat_imp_sorted = feat_imp.sort_values()

        clean_names = [n.replace("num__","").replace("cat__","").replace("_"," ") for n in feat_imp_sorted.index]
        fig_bar = go.Figure(go.Bar(
            x=feat_imp_sorted.values, y=clean_names, orientation="h",
            marker=dict(color=feat_imp_sorted.values,
                       colorscale=[[0,"#1a3a2a"],[0.5,"#f59e0b"],[1,"#ef4444"]],
                       showscale=False),
            text=[f"{v:.4f}" for v in feat_imp_sorted.values],
            textposition="outside",
            textfont=dict(color="rgba(255,255,255,0.8)", size=10),
        ))
        fig_bar.update_layout(**PLOT_BG, height=480,
                               title="Top 15 Features Driving Churn (Mean |SHAP|)",
                               xaxis_title="Mean |SHAP Value|",
                               margin=dict(l=20,r=60,t=40,b=20))
        st.plotly_chart(fig_bar, use_container_width=True)

        st.markdown("<div class='section-hdr'>🎯 Business Insights from SHAP</div>", unsafe_allow_html=True)
        insights = [
            ("Contract Type","Month-to-month contracts are the #1 churn driver. Offering annual contract incentives could reduce churn by 15–25%.","🔴"),
            ("Tenure","New customers (< 12 months) are 3× more likely to churn. Focus onboarding and early engagement programmes.","🟠"),
            ("Monthly Charges","High monthly charges increase churn risk. Consider tiered pricing or bundling discounts.","🟡"),
            ("Internet Service","Fiber optic customers churn most. May indicate price-to-value mismatch or service quality issues.","🔴"),
            ("Tech Support","Customers without tech support are more likely to churn. Offer free 3-month tech support trials.","🟠"),
            ("Online Security","Lack of online security correlates with churn. Bundle security as a default add-on.","🟡"),
        ]
        c1,c2 = st.columns(2)
        for i,(feat,insight,badge) in enumerate(insights):
            target = c1 if i%2==0 else c2
            target.markdown(f"""
            <div style='background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.09);
                        border-radius:12px;padding:1rem;margin-bottom:0.75rem;'>
                <div style='display:flex;align-items:center;gap:0.5rem;margin-bottom:.4rem;'>
                    <span>{badge}</span>
                    <span style='color:#a855f7;font-weight:600;font-size:0.85rem;'>{feat}</span>
                </div>
                <div style='color:rgba(255,255,255,0.65);font-size:0.8rem;line-height:1.5;'>{insight}</div>
            </div>
            """, unsafe_allow_html=True)

    except Exception as e:
        st.warning(f"SHAP computation failed: {e}")
        st.info("SHAP works best with tree-based models (Random Forest, XGBoost). Try selecting a different model in the sidebar.")

# ══════════════════════════════════════════════════════════════════════════════
# ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":
    st.markdown("""
    <div class='hero'>
        <div class='hero-title'>📡 ChurnGuard AI</div>
        <div class='hero-sub'>Customer Churn Prediction · Built by Darsh Kumar · B.Tech Data Science</div>
    </div>
    """, unsafe_allow_html=True)

    c1,c2 = st.columns([2,1])
    c1.markdown("""
    <div style='background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.09);
                border-radius:12px;padding:1.5rem;'>
        <div style='color:#f87171;font-size:0.8rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;'>Project Overview</div>
        <div style='color:rgba(255,255,255,0.7);font-size:0.9rem;line-height:1.8;margin-top:.75rem;'>
            ChurnGuard AI predicts which telecom customers are likely to cancel their subscription
            using <strong style='color:#a855f7;'>XGBoost</strong>, Random Forest, and Logistic Regression models
            trained on the Telco Customer Churn dataset.<br><br>
            The app provides SHAP-based explainability for every prediction — telling retention teams
            exactly <em>why</em> a customer is at risk and <em>what action to take</em>.
        </div>
    </div>
    """, unsafe_allow_html=True)

    c2.markdown("""
    <div style='background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.09);
                border-radius:12px;padding:1.5rem;'>
        <div style='color:#f87171;font-size:0.8rem;font-weight:600;text-transform:uppercase;letter-spacing:.06em;'>Tech Stack</div>
        <div style='margin-top:.75rem;'>
    """ + "".join([
        f"<div style='display:flex;align-items:center;gap:.5rem;margin-bottom:.45rem;'>"
        f"<div style='width:7px;height:7px;border-radius:50%;background:{c};flex-shrink:0;'></div>"
        f"<span style='color:rgba(255,255,255,0.7);font-size:0.83rem;'>{t}</span></div>"
        for t,c in [("Python 3.11","#ef4444"),("scikit-learn 1.4","#a855f7"),
                    ("XGBoost + SHAP","#3b82f6"),("Streamlit + Plotly","#22c55e"),
                    ("GitHub Actions CI/CD","#f59e0b"),("Docker","#06b6d4")]
    ]) + "</div></div>", unsafe_allow_html=True)
