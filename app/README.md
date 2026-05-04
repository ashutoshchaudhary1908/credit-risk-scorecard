# Credit Risk Scorecard 💳

An end-to-end credit risk model built using Python, replicating what banks use in production.

## What this project does
- Predicts probability of loan default for any applicant
- Converts prediction into a 300–850 credit score (like CIBIL)
- Explains WHY each person got their score using SHAP

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn, XGBoost
- SHAP for explainability
- Streamlit for interactive app

## Model Performance
| Model | AUC | Gini | KS |
|---|---|---|---|
| Logistic Regression | 0.737 | 0.474 | ~0.35 |
| XGBoost | 0.657 | 0.314 | ~0.28 |

## Project Structure
- notebooks/ — EDA, WoE/IV, Modeling, SHAP analysis
- app/ — Streamlit web application
- src/ — Saved model files

## Key Concepts Used
- WoE (Weight of Evidence) & IV (Information Value)
- PDO Scorecard Scaling (Points to Double Odds)
- KS Statistic & Gini Coefficient
- SHAP Explainability
- Class imbalance handling

## Dataset
Home Credit Default Risk — Kaggle
300K+ loan applications, 122 features

## How to Run
1. Clone this repo
2. pip install -r requirements.txt
3. Download application_train.csv from Kaggle into /data folder
4. Run notebooks in order (01 to 06)
5. streamlit run app/app.py