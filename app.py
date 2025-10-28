# app.py
# ─────────────────────────────────────────────────────────────────────────────
# Solar Flare Predictor Streamlit App
#
# This script launches a Streamlit web interface that allows users to select
# any date between 1970 and 2100 and receive two predictions:
#   1. Whether a solar flare will occur on that date (binary classifier)
#   2. If a flare is predicted, its intensity class (B, C, M, or X)
#
# It loads two pre-trained Random Forest models (`binary_model.pkl` and
# `multi_model.pkl`), reconstructs exactly the same four input features
# (year, month, dayofweek, cycle_phase) used in training, and displays the
# results interactively.
#
# Usage:
#   > streamlit run app.py
# ─────────────────────────────────────────────────────────────────────────────

import streamlit as st
import pandas as pd
import joblib
from datetime import datetime

# ── Load your trained models (must match your feature schema) ──────────
rf_binary = joblib.load("binary_model.pkl")
rf_multi  = joblib.load("multi_model.pkl")

# ── UI ────────────────────────────────────────────────────────────────
st.title("🌞 Solar Flare Predictor")

date = st.date_input(
    "Select a date",
    value=datetime.today(),
    min_value=datetime(1970, 1, 1),
    max_value=datetime(2100, 12, 31),
)

# ── Feature extraction (hybrid year + cycle_phase) ────────────────────
year         = date.year
month        = date.month
dayofweek    = date.weekday()                # Monday=0
day_of_year  = date.timetuple().tm_yday      # 1–365

# Recreate cycle_phase exactly as in training
cycle_years    = (year - 2007) % 11
cycle_fraction = day_of_year / 365
cycle_phase    = cycle_years + cycle_fraction

# Build DataFrame with the exact 4 features
X = pd.DataFrame(
    [[year, month, dayofweek, cycle_phase]],
    columns=["year", "month", "dayofweek", "cycle_phase"]
)

# ── Predictions ───────────────────────────────────────────────────────
will_flare = rf_binary.predict(X)[0]
flare_type = rf_multi.predict(X)[0] if will_flare else "None"

st.markdown(f"## 🔥 Flare likely: **{'Yes' if will_flare else 'No'}**")
if will_flare:
    st.markdown(f"## ⚡ Predicted class: **{flare_type}**")
