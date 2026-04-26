BOROUGHS = [
    'Barking and Dagenham', 'Barnet', 'Bexley', 'Brent', 'Bromley',
    'Camden', 'City of London', 'Croydon', 'Ealing', 'Enfield',
    'Greenwich', 'Hackney', 'Hammersmith and Fulham', 'Haringey',
    'Harrow', 'Havering', 'Hillingdon', 'Hounslow', 'Islington',
    'Kensington and Chelsea', 'Kingston upon Thames', 'Lambeth',
    'Lewisham', 'Merton', 'Newham', 'Redbridge', 'Richmond upon Thames',
    'Southwark', 'Sutton', 'Tower Hamlets', 'Waltham Forest',
    'Wandsworth', 'Westminster'
]

CATEGORIES = [
    'Burglary', 'Criminal Damage', 'Drugs', 'Fraud or Forgery',
    'Other Notifiable Offences', 'Robbery', 'Sexual Offences',
    'Theft and Handling', 'Violence Against the Person'
]

HIGH_BIAS_BOROUGHS = ['Camden', 'City of London', 'Westminster', 'Kensington and Chelsea']

BIAS_VALUES = {
    'Camden':                 13.94,
    'City of London':          7.78,
    'Westminster':             6.56,
    'Kensington and Chelsea': -4.62,
}

# ── Dissertation model results ────────────────────────────────────────────────
MODEL_RESULTS = {
    "Linear Regression": {"test1_rmse": 33.94, "test1_r2": 0.987, "test2_rmse": 30.68, "test2_r2": 0.981},
    "Random Forest":     {"test1_rmse": 33.22, "test1_r2": 0.987, "test2_rmse": 32.83, "test2_r2": 0.979},
    "XGBoost":           {"test1_rmse": 33.65, "test1_r2": 0.987, "test2_rmse": 49.91, "test2_r2": 0.951},
}

# ── Bias / fairness results ───────────────────────────────────────────────────
BIAS_RESULTS = {
    "test1_gap":  11.30,
    "test2_gap":  18.56,
    "drift_pct":  64.0,
}

MITIGATION_RESULTS = {
    "baseline":      {"rmse": 32.83, "r2": 0.979, "gap": 18.56},
    "per_capita":    {"rmse": 102.57, "r2": 0.792, "gap": 341.24, "failed": True},
    "weighted_loss": {"rmse": 33.00,  "r2": 0.978, "gap": 14.15,  "failed": False},
}

# ── Feature importance (Random Forest) ───────────────────────────────────────
FEATURE_IMPORTANCE = {
    "Rolling Mean 3": 0.7967,
    "Lag 3 (t-3)":    0.0867,
    "Rolling Mean 6": 0.0495,
    "Lag 1 (t-1)":    0.0311,
    "Lag 6 (t-6)":    0.0302,
    "Month Cos":      0.0021,
    "Month Sin":      0.0019,
    "Borough":        0.0014,
    "Crime Category": 0.0004,
}

# ── Per-borough bias (Test2 — 2023–2025) ─────────────────────────────────────
BOROUGH_BIAS_TEST2 = {
    "Camden":                  13.94,
    "City of London":           7.78,
    "Westminster":              6.56,
    "Southwark":                1.82,
    "Barking and Dagenham":     0.46,
    "Hounslow":                 0.28,
    "Hillingdon":               0.03,
    "Redbridge":                0.03,
    "Waltham Forest":           0.02,
    "Newham":                  -0.28,
    "Bexley":                  -0.29,
    "Tower Hamlets":           -0.38,
    "Kingston upon Thames":    -0.37,
    "Sutton":                  -0.48,
    "Richmond upon Thames":    -0.60,
    "Enfield":                 -0.70,
    "Havering":                -0.83,
    "Merton":                  -0.87,
    "Ealing":                  -0.89,
    "Harrow":                  -0.94,
    "Bromley":                 -1.03,
    "Greenwich":               -1.06,
    "Brent":                   -1.08,
    "Croydon":                 -1.13,
    "Wandsworth":              -1.55,
    "Islington":               -1.56,
    "Lambeth":                 -1.64,
    "Barnet":                  -1.82,
    "Hackney":                 -2.18,
    "Lewisham":                -2.31,
    "Haringey":                -2.49,
    "Hammersmith and Fulham":  -2.02,
    "Kensington and Chelsea":  -4.62,
}

# ── Plotly chart base layout (dark theme) ────────────────────────────────────
CHART_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#E8EDF5', family='Arial'),
    margin=dict(l=40, r=40, t=60, b=40),
)

# ── Custom CSS (injected once in app.py) ─────────────────────────────────────
CUSTOM_CSS = """
<style>
    .stApp { background-color: #0F1923; }
    .stTabs [data-baseweb="tab-list"] {
        background-color: #1A2535;
        border-radius: 8px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #8899AA;
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1B3A6B !important;
        color: #FFFFFF !important;
        border-radius: 6px;
    }
    [data-testid="metric-container"] {
        background-color: #1A2535;
        border: 1px solid #2A3F5F;
        border-radius: 10px;
        padding: 16px;
    }
    [data-testid="stMetricLabel"] { color: #8899AA !important; }
    [data-testid="stMetricValue"] { color: #E8EDF5 !important; font-size: 2rem !important; }
    .forecast-card {
        background: linear-gradient(135deg, #1A2535 0%, #1B3A6B 100%);
        border: 1px solid #2A5298;
        border-radius: 16px;
        padding: 32px;
        text-align: center;
        margin: 16px 0;
    }
    .forecast-number {
        font-size: 4rem;
        font-weight: 800;
        color: #2ECC71;
        line-height: 1;
    }
    .forecast-label {
        font-size: 1rem;
        color: #8899AA;
        margin-top: 8px;
    }
    h1, h2, h3 { color: #E8EDF5 !important; }
    .stDataFrame { border-radius: 8px; overflow: hidden; }
    .stButton > button {
        background-color: #1B3A6B;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background-color: #2A5298;
        transform: translateY(-1px);
    }
    .stAlert { border-radius: 8px; }
    .stSelectbox > div > div {
        background-color: #1A2535 !important;
        border-color: #2A3F5F !important;
        color: #E8EDF5 !important;
    }
    .pipeline-box {
        background-color: #1A2535;
        border: 1px solid #2A3F5F;
        border-radius: 12px;
        padding: 24px;
        color: #E8EDF5;
        line-height: 2.2;
        text-align: center;
    }
    .pipeline-arrow { color: #1ABC9C; font-size: 1.4rem; }
    .pipeline-node {
        display: inline-block;
        background-color: #1B3A6B;
        border-radius: 6px;
        padding: 4px 12px;
        margin: 2px;
    }
</style>
"""
