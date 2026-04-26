import os
import pickle
import joblib
import pandas as pd
import streamlit as st
from sklearn.preprocessing import LabelEncoder

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")


# ── LOADERS ───────────────────────────────────────────────

@st.cache_data
def load_model_data():
    return pd.read_csv(os.path.join(DATA_DIR, 'model_ready_dataset.csv'))


@st.cache_data
def load_combined_data():
    try:
        return pd.read_csv(os.path.join(DATA_DIR, 'combined_crime_2008_2025.csv'))
    except:
        return load_model_data()


# ── MODEL LOADER ──────────────────────────────────────────

@st.cache_resource
def load_model_pkl():
    rf_model = joblib.load(os.path.join(DATA_DIR, 'rf_model.pkl'))

    with open(os.path.join(DATA_DIR, 'label_encoder_borough.pkl'), 'rb') as f:
        le_borough = pickle.load(f)

    with open(os.path.join(DATA_DIR, 'label_encoder_category.pkl'), 'rb') as f:
        le_category = pickle.load(f)

    return rf_model, le_borough, le_category


# ── FEATURE DETECTION (kept for compatibility) ─────────────

def detect_features(df):
    features = [
        'lag_1', 'lag_3', 'lag_6',
        'rolling_mean_3', 'rolling_mean_6',
        'month_sin', 'month_cos',
        'borough_enc', 'category_enc'
    ]
    return [f for f in features if f in df.columns]


# ── SAFE ENCODING ─────────────────────────────────────────

def _safe_encode(series, encoder):
    mapping = {cls: idx for idx, cls in enumerate(encoder.classes_)}
    return series.map(mapping).fillna(-1)


# ── COMPUTE BIAS (STABLE VERSION) ─────────────────────────

def compute_bias(_rf_model, df, _le_borough, _le_category, period='test2'):

    # ── Select period ─────────────────────────────────────
    if period == 'test2':
        subset = df[df['year'] >= 2023].copy()
    else:
        subset = df[df['year'] == 2016].copy()

    # ── Encode safely (NO crashes, NO re-fit) ─────────────
    if 'borough_enc' not in subset.columns and _le_borough is not None:
        subset['borough_enc'] = _safe_encode(subset['borough'], _le_borough)

    if 'category_enc' not in subset.columns and _le_category is not None:
        col = 'crime_category' if 'crime_category' in subset.columns else 'category'
        subset['category_enc'] = _safe_encode(subset[col], _le_category)

    # ── Use exact model features ──────────────────────────
    model_features = list(_rf_model.feature_names_in_)

    subset['predicted'] = _rf_model.predict(subset[model_features])
    subset['residual'] = subset['total_crimes'] - subset['predicted']

    # ── Aggregate bias ────────────────────────────────────
    bias = subset.groupby('borough').agg(
        mean_residual=('residual', 'mean'),
        abs_residual=('residual', lambda x: x.abs().mean()),
        n_records=('residual', 'count')
    ).round(2).reset_index()

    return bias