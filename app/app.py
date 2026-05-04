import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

st.set_page_config(page_title="Credit Risk Scorecard", page_icon="💳", layout="centered")

model_path = os.path.join(os.path.dirname(__file__), '..', 'src', 'lr_model.pkl')
train_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'train_woe.csv')

model = joblib.load(model_path)
train = pd.read_csv(train_path)
X_train = train.drop('TARGET', axis=1)

# SHAP explainer
explainer = shap.LinearExplainer(model, X_train)

def probability_to_score(prob, pdo=20, base_score=600, base_odds=50):
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    prob = np.clip(prob, 0.0001, 0.9999)
    odds = (1 - prob) / prob
    score = offset + factor * np.log(odds)
    return int(np.clip(score, 300, 850))

def get_risk_category(score):
    if score >= 750:
        return "Excellent", "✅ Very likely to approve"
    elif score >= 650:
        return "Good", "✅ Likely to approve"
    elif score >= 550:
        return "Fair", "⚠️ Review required"
    else:
        return "Poor", "❌ Likely to reject"

def get_woe(age, employment_years, annuity_bucket,
            loan_size, education, family_status,
            income_type, gender, region):
    woe = {}

    if age < 25: woe['DAYS_BIRTH_woe'] = -0.407
    elif age < 30: woe['DAYS_BIRTH_woe'] = -0.25
    elif age < 40: woe['DAYS_BIRTH_woe'] = 0.05
    elif age < 50: woe['DAYS_BIRTH_woe'] = 0.25
    elif age < 60: woe['DAYS_BIRTH_woe'] = 0.45
    else: woe['DAYS_BIRTH_woe'] = 0.539

    if employment_years < 1: woe['DAYS_EMPLOYED_woe'] = -0.375
    elif employment_years < 3: woe['DAYS_EMPLOYED_woe'] = -0.2
    elif employment_years < 5: woe['DAYS_EMPLOYED_woe'] = 0.1
    elif employment_years < 10: woe['DAYS_EMPLOYED_woe'] = 0.35
    else: woe['DAYS_EMPLOYED_woe'] = 0.581

    annuity_map = {
        'Very Low (< ₹5,000)':     2.710,
        'Low (₹5,000–15,000)':     1.0,
        'Medium (₹15,000–30,000)': 0.0,
        'High (₹30,000–60,000)':  -1.5,
        'Very High (> ₹60,000)':  -3.531
    }
    woe['AMT_ANNUITY_woe'] = annuity_map.get(annuity_bucket, 0.0)

    credit_map = {
        'Low (< ₹2L)':        0.433,
        'Medium (₹2L–5L)':    0.15,
        'High (₹5L–10L)':    -0.1,
        'Very High (> ₹10L)': -0.281
    }
    woe['AMT_CREDIT_woe'] = credit_map.get(loan_size, 0.15)

    edu_map = {
        'Higher Education':    1.678,
        'Incomplete Higher':   0.2,
        'Secondary Education': -0.1,
        'Lower Secondary':     -0.349
    }
    woe['NAME_EDUCATION_TYPE_woe'] = edu_map.get(education, 0.0)

    income_map = {
        'Pensioner':            0.439,
        'State Servant':        0.3,
        'Commercial Associate': 0.1,
        'Working':             -0.1,
        'Self-employed':       -0.5,
        'Unemployed':          -2.020
    }
    woe['NAME_INCOME_TYPE_woe'] = income_map.get(income_type, 0.0)

    family_map = {
        'Married':        0.342,
        'Widow':          0.2,
        'Separated':     -0.1,
        'Civil Marriage': -0.2,
        'Single':        -0.5
    }
    woe['NAME_FAMILY_STATUS_woe'] = family_map.get(family_status, 0.0)

    woe['CODE_GENDER_woe'] = 0.154 if gender == 'Female' else -0.3
    region_map = {1: 0.079, 2: -0.1, 3: -0.355}
    woe['REGION_RATING_CLIENT_woe'] = region_map.get(region, 0.0)

    return woe


# ── UI ───────────────────────────────────────────────────
st.title("💳 Credit Risk Scorecard")
st.markdown("Enter applicant details to generate a credit score with AI explanation.")
st.divider()

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", min_value=20, max_value=70, value=35)
    employment_years = st.slider("Years Employed", min_value=0, max_value=40, value=5)
    annuity_bucket = st.selectbox("Monthly Loan Payment", [
        'Very Low (< ₹5,000)', 'Low (₹5,000–15,000)',
        'Medium (₹15,000–30,000)', 'High (₹30,000–60,000)',
        'Very High (> ₹60,000)'
    ])
    loan_size = st.selectbox("Loan Amount", [
        'Low (< ₹2L)', 'Medium (₹2L–5L)',
        'High (₹5L–10L)', 'Very High (> ₹10L)'
    ])

with col2:
    education = st.selectbox("Education Level", [
        'Higher Education', 'Incomplete Higher',
        'Secondary Education', 'Lower Secondary'
    ])
    income_type = st.selectbox("Income Type", [
        'Pensioner', 'State Servant', 'Commercial Associate',
        'Working', 'Self-employed', 'Unemployed'
    ])
    family_status = st.selectbox("Family Status", [
        'Married', 'Widow', 'Separated', 'Civil Marriage', 'Single'
    ])
    gender = st.selectbox("Gender", ["Female", "Male"])
    region = st.selectbox("Region Risk Rating", [1, 2, 3],
                           help="1=Low risk, 3=High risk")

st.divider()

if st.button("Calculate Credit Score", use_container_width=True):

    woe_input = get_woe(age, employment_years, annuity_bucket,
                         loan_size, education, family_status,
                         income_type, gender, region)

    feature_names = model.feature_names_in_ if hasattr(model, 'feature_names_in_') else []
    sample = pd.DataFrame([{col: 0.0 for col in feature_names}])
    for col, val in woe_input.items():
        if col in sample.columns:
            sample[col] = val

    prob = model.predict_proba(sample)[0][1]
    score = probability_to_score(prob)
    category, recommendation = get_risk_category(score)

    # ── Score Results ─────────────────────────────────────
    st.markdown("## Results")
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("Credit Score", score)
    with col_b:
        st.metric("Risk Category", category)
    with col_c:
        st.metric("Default Probability", f"{round(prob * 100, 1)}%")

    st.markdown(f"### {recommendation}")
    progress = (score - 300) / (850 - 300)
    st.progress(progress)
    st.caption(f"300 (Poor) ◄──── {score} ────► 850 (Excellent)")

    # ── SHAP Explanation ──────────────────────────────────
    st.divider()
    st.markdown("## Why this score? — AI Explanation")
    st.markdown("Each bar shows how much a factor **helped ✅ or hurt ❌** this applicant's score.")

    shap_values = explainer(sample)

    fig, ax = plt.subplots(figsize=(10, 5))
    shap.plots.waterfall(shap_values[0], show=False, max_display=9)
    plt.title("Factor-by-Factor Score Explanation", fontsize=13, pad=15)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # ── Factor Breakdown ──────────────────────────────────
    st.divider()
    st.markdown("### Plain English Breakdown")

    # Get SHAP values per feature and explain in plain English
    shap_df = pd.DataFrame({
        'feature': sample.columns,
        'shap_value': shap_values.values[0]
    }).sort_values('shap_value', ascending=True)

    plain_names = {
        'DAYS_BIRTH_woe':            'Age',
        'DAYS_EMPLOYED_woe':         'Employment Stability',
        'AMT_ANNUITY_woe':           'Monthly Payment Burden',
        'AMT_CREDIT_woe':            'Loan Size',
        'NAME_EDUCATION_TYPE_woe':   'Education Level',
        'NAME_INCOME_TYPE_woe':      'Income Type',
        'NAME_FAMILY_STATUS_woe':    'Family Status',
        'CODE_GENDER_woe':           'Gender',
        'REGION_RATING_CLIENT_woe':  'Region Risk'
    }

    for _, row in shap_df.iterrows():
        name = plain_names.get(row['feature'], row['feature'])
        val = row['shap_value']
        if val < -0.05:
            st.markdown(f"- ✅ **{name}** helped your score (reduced default risk)")
        elif val > 0.05:
            st.markdown(f"- ❌ **{name}** hurt your score (increased default risk)")
        else:
            st.markdown(f"- ➡️ **{name}** had little impact on your score")