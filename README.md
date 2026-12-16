# Customer Churn Prediction App

An interactive Streamlit web application that estimates telecom customer churn probability, flags high-risk accounts using a tuned probability threshold, highlights top model drivers, and suggests targeted retention actions.

## Live Demo & Links
- **Live App:** [Customer Churn Prediction Streamlit App](https://customer-churn-prediction-app-5wrpmogd9mef9nrdgvnuse.streamlit.app/)
- **Streamlit Community Cloud:** [share.streamlit.io](https://share.streamlit.io/)
- **GitHub Repository:** [Customer-Churn-Prediction-Streamlit](https://github.com/bhardwajrenuka94/Customer-Churn-Prediction-Streamlit)
- **LinkedIn:** [Renuka Bhardwaj](https://www.linkedin.com/in/renuka-bhardwaj-9b93b62a7)
- **Documentation:** [Scikit-Learn Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) | [Imbalanced-Learn SMOTE](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTE.html) | [Streamlit Docs](https://docs.streamlit.io/) | [Plotly Python](https://plotly.com/python/)

## Overview
- **Problem:** Identify telecom customers likely to churn early so retention teams can act before revenue is lost.
- **Dataset:** Telco Customer Churn dataset (7,043 customer records; 19 input features after removing `customerID` and target `Churn`, with `TotalCharges` coerced to numeric).
- **Model:** Random Forest Classifier (`n_estimators=200`, `max_depth=10`, `min_samples_leaf=4`, `class_weight="balanced"`).
- **Performance:** Achieves ~0.84 AUC-ROC on the held-out test set.

## Key Engineering & Modeling Decisions
- **Leakage-Free Preprocessing:** Train-test split (`80/20`, stratified on `Churn`) happens before median numeric imputation, categorical encoding (`OrdinalEncoder` with unknown handling), `SMOTE` (`k_neighbors=3`), and `StandardScaler` fitting.
- **Imbalance & Threshold Tuning:** Because churn is imbalanced, decision threshold is tuned on the precision-recall curve rather than relying blindly on a default `0.50` cutoff.
- **Aligned Inference:** Input features are mapped in the exact training feature order (`feature_columns.pkl`) and scaled with `scaler.pkl` before computing churn probability.
- **Interactive App (`app.py`):** Displays churn probability, risk tier (`HIGH RISK`, `MEDIUM RISK`, `LOW RISK`), cutoff decision, Plotly risk gauge, top model feature importances, and rule-based retention recommendations.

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
