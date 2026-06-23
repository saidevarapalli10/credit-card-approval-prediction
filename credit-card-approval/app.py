"""
Credit Card Approval Predictor -- Streamlit demo app.

Loads a pre-trained model (see train_model.py) and lets a visitor enter
applicant details to get a live approval prediction, alongside the
exploratory data analysis from the original notebook.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "credit_card.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")

st.set_page_config(
    page_title="Credit Card Approval Predictor",
    page_icon="🪙",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Theme / CSS -- ledger & rubber-stamp aesthetic
# ---------------------------------------------------------------------------
INK = "#16223B"
PARCHMENT = "#F7F3E9"
PANEL = "#EFE8D8"
GREEN = "#2F6E4F"
RED = "#A63D40"
GOLD = "#C9A227"

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Libre+Baskerville:ital,wght@0,400;0,700;1,400&family=IBM+Plex+Mono:wght@400;500&family=Source+Sans+3:wght@400;500;600&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Source Sans 3', sans-serif;
        color: {INK};
    }}
    .stApp {{
        background-color: {PARCHMENT};
    }}
    h1, h2, h3 {{
        font-family: 'Libre Baskerville', serif !important;
        color: {INK} !important;
    }}
    .ledger-header {{
        border-bottom: 3px double {INK};
        padding-bottom: 0.6rem;
        margin-bottom: 1.4rem;
    }}
    .eyebrow {{
        font-family: 'IBM Plex Mono', monospace;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        font-size: 0.78rem;
        color: {GOLD};
        font-weight: 500;
    }}
    .ledger-card {{
        background: #FFFEFA;
        border: 1px solid #D9CFB5;
        border-radius: 2px;
        padding: 1.4rem 1.6rem;
        box-shadow: 0 1px 0 rgba(22,34,59,0.04);
    }}
    .stamp-wrap {{
        display: flex;
        align-items: center;
        justify-content: center;
        padding: 1.2rem 0;
    }}
    .stamp {{
        font-family: 'IBM Plex Mono', monospace;
        font-weight: 700;
        font-size: 2.1rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        padding: 0.55rem 1.6rem;
        border: 5px solid currentColor;
        border-radius: 8px;
        transform: rotate(-6deg);
        display: inline-block;
        animation: stampIn 0.35s cubic-bezier(.36,1.7,.55,1) both;
    }}
    @keyframes stampIn {{
        0% {{ transform: rotate(-6deg) scale(2.2); opacity: 0; }}
        70% {{ opacity: 1; }}
        100% {{ transform: rotate(-6deg) scale(1); opacity: 1; }}
    }}
    .stamp.approved {{ color: {GREEN}; }}
    .stamp.declined {{ color: {RED}; }}
    .metric-mono {{
        font-family: 'IBM Plex Mono', monospace;
    }}
    footer {{visibility: hidden;}}
    .app-footer {{
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        color: #8A8268;
        text-align: center;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #D9CFB5;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_model_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "model.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    car_encoder = joblib.load(os.path.join(MODEL_DIR, "car_encoder.joblib"))
    realty_encoder = joblib.load(os.path.join(MODEL_DIR, "realty_encoder.joblib"))
    edu_encoder = joblib.load(os.path.join(MODEL_DIR, "edu_encoder.joblib"))
    with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
        metadata = json.load(f)
    return model, scaler, car_encoder, realty_encoder, edu_encoder, metadata


def ensure_artifacts_exist():
    """Generate the dataset and train the model on first run if they're missing
    (e.g. a fresh deploy on Streamlit Cloud that only has the source files)."""
    needs_data = not os.path.exists(DATA_PATH)
    needs_model = not os.path.exists(os.path.join(MODEL_DIR, "model.joblib"))
    if needs_data:
        import generate_data  # noqa: F401  -- running this module writes data/credit_card.csv
    if needs_data or needs_model:
        import train_model  # noqa: F401  -- running this module writes model/*.joblib


ensure_artifacts_exist()

df = load_data()
model, scaler, car_encoder, realty_encoder, edu_encoder, metadata = load_model_artifacts()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="ledger-header">', unsafe_allow_html=True)
st.markdown('<div class="eyebrow">Underwriting Demo &middot; Machine Learning</div>', unsafe_allow_html=True)
st.markdown("# Credit Card Approval Predictor")
st.markdown(
    "A live demo that scores a credit card application the way a bank's first-pass "
    "underwriting model might &mdash; trained on applicant income, assets, and education."
)
st.markdown('</div>', unsafe_allow_html=True)

tab_predict, tab_explore, tab_about = st.tabs(["🪙  Try the predictor", "📊  Explore the data", "📁  About this project"])

# ---------------------------------------------------------------------------
# TAB 1 -- Predictor
# ---------------------------------------------------------------------------
with tab_predict:
    left, right = st.columns([1, 1], gap="large")

    with left:
        st.markdown('<div class="ledger-card">', unsafe_allow_html=True)
        st.markdown("##### Applicant details")

        income = st.slider(
            "Annual income (₹)", min_value=30000, max_value=1000000,
            value=240000, step=5000, format="₹%d",
        )
        owned_car = st.radio("Owns a car?", ["Yes", "No"], horizontal=True)
        owned_realty = st.radio("Owns property?", ["Yes", "No"], horizontal=True)
        education = st.selectbox("Education level", sorted(metadata["education_classes"]))

        predict_clicked = st.button("Submit application", type="primary", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="ledger-card">', unsafe_allow_html=True)
        st.markdown("##### Decision")

        if predict_clicked:
            row = pd.DataFrame([{
                "Owned_Car": car_encoder.transform(["Y" if owned_car == "Yes" else "N"])[0],
                "Owned_Realty": realty_encoder.transform(["Y" if owned_realty == "Yes" else "N"])[0],
                "Total_Income": income,
                "Education_Type": edu_encoder.transform([education])[0],
            }])
            row_scaled = scaler.transform(row)
            pred = model.predict(row_scaled)[0]
            proba = model.predict_proba(row_scaled)[0]

            if pred == 0:
                st.markdown(
                    '<div class="stamp-wrap"><div class="stamp approved">✓ Approved</div></div>',
                    unsafe_allow_html=True,
                )
                conf = proba[0]
            else:
                st.markdown(
                    '<div class="stamp-wrap"><div class="stamp declined">✗ Declined</div></div>',
                    unsafe_allow_html=True,
                )
                conf = proba[1]

            st.markdown(
                f'<p class="metric-mono" style="text-align:center; color:#5b5640;">'
                f'model confidence: {conf:.0%}</p>',
                unsafe_allow_html=True,
            )
            st.caption(
                f"Model: **{metadata['best_model_name']}** &middot; "
                f"test accuracy on held-out data: **{metadata['accuracy']:.0%}**"
            )
        else:
            st.info("Fill in the applicant details and click **Submit application** to see a decision.")
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown(
        "<p style='font-size:0.82rem; color:#8A8268; margin-top:1rem;'>"
        "Trained on a synthetic dataset with realistic income/education/asset relationships "
        "(see <em>About this project</em>). Not financial advice &mdash; for demonstration only."
        "</p>", unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# TAB 2 -- EDA
# ---------------------------------------------------------------------------
with tab_explore:
    st.markdown("##### A look at the underlying applicant data")

    c1, c2 = st.columns(2, gap="large")

    with c1:
        gender_income = df.groupby("Applicant_Gender")["Total_Income"].mean().reset_index()
        fig = px.bar(
            gender_income, x="Applicant_Gender", y="Total_Income",
            color_discrete_sequence=[GREEN],
            title="Average income by gender",
        )
        fig.update_layout(plot_bgcolor=PARCHMENT, paper_bgcolor=PARCHMENT, font_color=INK)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        status_counts = df["Status"].value_counts().rename({0: "Approved", 1: "Rejected"})
        fig2 = go.Figure(data=[go.Pie(
            labels=status_counts.index, values=status_counts.values,
            marker=dict(colors=[GREEN, RED]), hole=0.45,
        )])
        fig2.update_layout(
            title="Approval status breakdown",
            plot_bgcolor=PARCHMENT, paper_bgcolor=PARCHMENT, font_color=INK,
        )
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2, gap="large")

    with c3:
        income_by_edu = df.groupby("Education_Type")["Total_Income"].mean().sort_values().reset_index()
        fig3 = px.bar(
            income_by_edu, x="Total_Income", y="Education_Type", orientation="h",
            color_discrete_sequence=[GOLD],
            title="Average income by education level",
        )
        fig3.update_layout(plot_bgcolor=PARCHMENT, paper_bgcolor=PARCHMENT, font_color=INK)
        st.plotly_chart(fig3, use_container_width=True)

    with c4:
        approval_by_realty = (
            df.assign(Approved=(df["Status"] == 0))
            .groupby("Owned_Realty")["Approved"].mean().reset_index()
        )
        fig4 = px.bar(
            approval_by_realty, x="Owned_Realty", y="Approved",
            color_discrete_sequence=[INK],
            title="Approval rate by property ownership",
        )
        fig4.update_layout(
            yaxis_tickformat=".0%",
            plot_bgcolor=PARCHMENT, paper_bgcolor=PARCHMENT, font_color=INK,
        )
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("##### Raw data sample")
    st.dataframe(df.sample(10, random_state=1), use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 3 -- About
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown(
        """
        ##### What this project does

        This app demonstrates an end-to-end machine learning workflow for predicting
        credit card application outcomes:

        1. **Exploratory data analysis** — understanding income, education, and
           asset patterns across applicants.
        2. **Feature encoding & scaling** — converting categorical fields
           (car/property ownership, education) into model-ready numeric form.
        3. **Model comparison** — Logistic Regression, Decision Tree, and KNN
           were trained and compared; the best performer is used here.
        4. **Live prediction** — the trained model scores new applications in
           real time.

        ##### Data note

        The original notebook referenced a private local dataset. For this public,
        runnable demo, a synthetic dataset was generated with the same column
        schema and realistic, internally consistent relationships between income,
        education, assets, and approval outcome — so the full pipeline runs
        end-to-end for anyone, with no private files required.

        ##### Tech stack

        Python · pandas · scikit-learn · Streamlit · Plotly
        """
    )
    st.markdown("###### Model leaderboard")
    results_df = pd.DataFrame(
        list(metadata["all_results"].items()), columns=["Model", "Accuracy"]
    ).sort_values("Accuracy", ascending=False)
    st.dataframe(results_df, use_container_width=True, hide_index=True)

st.markdown(
    '<div class="app-footer">credit-card-approval-predictor &middot; built with streamlit</div>',
    unsafe_allow_html=True,
)
