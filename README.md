# Customer Churn Prediction App

Predicts telecom customer churn risk using a Random Forest classifier trained with SMOTE and precision-recall threshold tuning.

## Overview
- **Dataset:** Telco Customer Churn (7,043 records, 19 features)
- **Model:** Random Forest (`n_estimators=200`, `max_depth=10`, `min_samples_leaf=4`, `class_weight="balanced"`)
- **Imbalance & Cutoff:** SMOTE applied on training split only; decision threshold tuned via precision-recall curve
- **AUC-ROC:** ~0.84

## Project Structure
```text
Customer-Churn-Prediction-Streamlit/
├── app.py
├── churn_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── model.pkl
├── scaler.pkl
├── feature_columns.pkl
└── threshold.pkl