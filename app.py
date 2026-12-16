import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Customer Churn Prediction", page_icon="🔮", layout="wide")


@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open("feature_columns.pkl", "rb") as f:
        features = pickle.load(f)
    try:
        with open("threshold.pkl", "rb") as f:
            threshold = float(pickle.load(f))
    except FileNotFoundError:
        threshold = 0.5
    return model, scaler, features, threshold


model, scaler, FEATURES, THRESHOLD = load_artifacts()

with st.sidebar:
    st.header("🔮 Churn Predictor")
    st.caption("Random Forest + SMOTE | AUC-ROC: ~0.84")
    st.metric("Optimal Cutoff", f"{THRESHOLD:.2f}")

st.title("Customer Churn Prediction")
st.caption("Enter customer profile details to estimate churn probability and retention actions.")

c1, c2, c3 = st.columns(3)

with c1:
    st.subheader("Account")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    MonthlyCharges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 65.0, 0.5)
    TotalCharges = st.number_input("Total Charges ($)", 0.0, 20000.0, float(round(tenure * MonthlyCharges, 2)), 10.0)
    SeniorCitizen = 1 if st.checkbox("Senior Citizen (65+)") else 0

with c2:
    st.subheader("Contract & Billing")
    Contract = {"Month-to-Month": 0, "One Year": 1, "Two Year": 2}[
        st.selectbox("Contract Type", ["Month-to-Month", "One Year", "Two Year"])
    ]
    PaymentMethod = {
        "Electronic Check": 0, "Mailed Check": 1,
        "Bank Transfer (Auto)": 2, "Credit Card (Auto)": 3
    }[st.selectbox("Payment Method", ["Electronic Check", "Mailed Check", "Bank Transfer (Auto)", "Credit Card (Auto)"])]
    PaperlessBilling = 1 if st.radio("Paperless Billing", ["No", "Yes"], horizontal=True) == "Yes" else 0
    InternetService = {"No Internet": 0, "DSL": 1, "Fiber Optic": 2}[
        st.selectbox("Internet Service", ["No Internet", "DSL", "Fiber Optic"])
    ]
    MultipleLines = {"No Phone Service": 0, "No": 1, "Yes": 2}[
        st.selectbox("Multiple Lines", ["No Phone Service", "No", "Yes"])
    ]

with c3:
    st.subheader("Services & Personal")
    OnlineSecurity = 1 if st.radio("Online Security", ["No", "Yes"], horizontal=True) == "Yes" else 0
    OnlineBackup = 1 if st.radio("Online Backup", ["No", "Yes"], horizontal=True) == "Yes" else 0
    DeviceProtection = 1 if st.radio("Device Protection", ["No", "Yes"], horizontal=True) == "Yes" else 0
    TechSupport = 1 if st.radio("Tech Support", ["No", "Yes"], horizontal=True) == "Yes" else 0
    StreamingTV = 1 if st.radio("Streaming TV", ["No", "Yes"], horizontal=True) == "Yes" else 0
    StreamingMovies = 1 if st.radio("Streaming Movies", ["No", "Yes"], horizontal=True) == "Yes" else 0
    gender = 1 if st.radio("Gender", ["Female", "Male"], horizontal=True) == "Male" else 0
    Partner = 1 if st.checkbox("Has Partner") else 0
    Dependents = 1 if st.checkbox("Has Dependents") else 0

if st.button("Predict Churn Probability", type="primary", use_container_width=True):
    input_dict = {
        "gender": gender, "SeniorCitizen": SeniorCitizen, "Partner": Partner,
        "Dependents": Dependents, "tenure": tenure, "PhoneService": 1,
        "MultipleLines": MultipleLines, "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity, "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection, "TechSupport": TechSupport,
        "StreamingTV": StreamingTV, "StreamingMovies": StreamingMovies,
        "Contract": Contract, "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod, "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges,
    }
    row = np.array([[float(input_dict.get(col, 0)) for col in FEATURES]])
    prob = float(model.predict_proba(scaler.transform(row))[0][1])
    pct = round(prob * 100, 1)

    if prob >= 0.65:
        risk, color = "HIGH RISK", "#ff4b4b"
    elif prob >= 0.35:
        risk, color = "MEDIUM RISK", "#ffa500"
    else:
        risk, color = "LOW RISK", "#00cc66"

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Churn Probability", f"{pct}%")
    m2.metric("Risk Tier", risk)
    m3.metric("Decision (@ Cutoff)", "Churn" if prob >= THRESHOLD else "Retain")

    g_col, f_col = st.columns(2)
    with g_col:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=pct, number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color}}
        ))
        fig.update_layout(height=240, margin=dict(t=20, b=10, l=20, r=20), title="Risk Gauge")
        st.plotly_chart(fig, use_container_width=True)

    with f_col:
        top6 = pd.Series(model.feature_importances_, index=FEATURES).sort_values().tail(6)
        fig_bar = go.Figure(go.Bar(x=top6.values, y=top6.index, orientation="h", marker_color="#00b4d8"))
        fig_bar.update_layout(height=240, margin=dict(t=30, b=10, l=10, r=10), title="Top Model Drivers")
        st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("💡 Recommended Retention Actions")
    recs = []
    if Contract == 0:
        recs.append("Offer a 10–15% discount to upgrade from Month-to-Month to an annual plan.")
    if MonthlyCharges > 70:
        recs.append("Review high monthly billing; offer a loyalty bundle or bill credit.")
    if tenure < 12:
        recs.append("First-year customer — schedule proactive onboarding/support check-in.")
    if not TechSupport or not OnlineSecurity:
        recs.append("Offer a free trial of Online Security / Tech Support add-ons.")
    if not recs:
        recs.append("Low churn risk — maintain standard engagement or offer loyalty perks.")
    for r in recs:
        st.info(r)