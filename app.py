"""
London Crime Prediction Dashboard
BSc Computer Science — LSBU CSI-6-CSP — 2025/26
"""

import streamlit as st

# ── 1. Page config — MUST be first ────────────────────────
st.set_page_config(
    page_title="London Crime Prediction",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── 2. Imports ───────────────────────────────────────────
import os
from constants import CUSTOM_CSS
from data_utils import (
    load_model_data,
    load_combined_data,
    load_model_pkl,
    compute_bias,
)

from tab1_overview import render_overview
from tab2_forecast import render_forecast
from tab3_bias_map import render_bias_map
from tab4_fairness import render_fairness

# ── 3. Inject CSS ─────────────────────────────────────────
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ── 4. Load data ─────────────────────────────────────────
df_model = load_model_data()
df_combined = load_combined_data()

# Store for compatibility (used elsewhere)
st.session_state['_model_df'] = df_model

# ── 5. Load model (NO fallback training anymore) ──────────
rf_model, le_borough, le_category = load_model_pkl()
features = list(rf_model.feature_names_in_)

# Store encoders globally (used by compute_bias & tabs)
st.session_state['_le_borough'] = le_borough
st.session_state['_le_category'] = le_category

# ── 6. Prepare dataframe (NO manual encoding here) ───────
_df = df_model.copy()

# ── 7. Precompute bias ───────────────────────────────────
bias_df = compute_bias(
    rf_model,
    _df,
    le_borough,
    le_category,
    period='test2'
)

# ── 8. Header ────────────────────────────────────────────
st.markdown(
    """
    <div style="padding:24px 0 8px 0;">
      <h1 style="margin:0;font-size:2.2rem;color:#E8EDF5;">
        🔮 London Crime Prediction Dashboard
      </h1>
      <p style="margin:4px 0 0 0;color:#8899AA;font-size:1rem;">
        Spatial-Temporal Forecasting with Fairness Evaluation ·
        BSc Computer Science — LSBU CSI-6-CSP — 2025/26
      </p>
    </div>
    <hr style="border-color:#2A3F5F;margin:8px 0 16px 0;">
    """,
    unsafe_allow_html=True
)

# ── 9. Tabs ──────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Project Overview",
    "🔮 Crime Forecast",
    "🗺️ Bias Map",
    "⚖️ Fairness Analysis",
])

with tab1:
    render_overview(df_combined)

with tab2:
    render_forecast(_df, rf_model, le_borough, le_category, bias_df, features)

with tab3:
    render_bias_map(rf_model, _df)

with tab4:
    render_fairness()