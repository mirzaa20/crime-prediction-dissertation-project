# PRD — London Crime Prediction Dashboard
## Streamlit Application for CSI-6-CSP Final Year Project Viva

**Version:** 1.0  
**Stack:** Python · Streamlit · Plotly · Folium · Scikit-learn · XGBoost · Pandas  
**Deploy target:** Streamlit Community Cloud (free tier)  
**Viva context:** This app is the tangible deliverable for the LSBU BSc Computer Science dissertation *"Spatial-Temporal Crime Prediction with Fairness Evaluation across London Boroughs"*

---

## 1. Project Overview

### 1.1 Purpose
Build a four-tab interactive dashboard that demonstrates the dissertation pipeline end-to-end. The assessor should be able to:
1. Understand the project in 30 seconds from the overview tab
2. Make a live crime forecast for any borough and category
3. Explore the spatial bias map interactively
4. See the fairness mitigation results side by side

### 1.2 Non-goals
- No user accounts, no database, no backend API
- No real-time data fetching during the demo (all data pre-loaded from CSV)
- No deployment to a custom domain (Streamlit Cloud URL is sufficient)

### 1.3 Success criteria for viva
- App loads within 5 seconds on the lab machine
- Forecast tab produces a prediction within 2 seconds of button click
- All four tabs are functional with no errors
- Assessor can interact with the map without assistance

---

## 2. Data Requirements

### 2.1 Files needed in the repo
All files go in a `/data/` folder at the root of the repo.

| Filename | Source | Description |
|---|---|---|
| `model_ready_dataset.csv` | Google Drive | 36,971 rows — the feature-engineered dataset |
| `combined_crime_2008_2025.csv` | Google Drive | 40,169 rows — raw combined dataset |
| `model_results.csv` | Google Drive | 6-row performance summary table |
| `fairness_summary.csv` | Google Drive | 3-row mitigation comparison table |
| `london_boroughs.geojson` | Download from `https://raw.githubusercontent.com/radoi/datajournalism-resources/master/json-files/london_boroughs_dl.json` | Borough boundary polygons for the choropleth map |

### 2.2 Model strategy
**Do not save and load a `.pkl` file.** Retrain the Random Forest on app startup from `model_ready_dataset.csv`. It trains in under 10 seconds and avoids sklearn version mismatch errors on Streamlit Cloud.

Use `@st.cache_resource` on the training function so it only trains once per session.

```python
@st.cache_resource
def train_model(df):
    # train Random Forest here
    return rf_model, le_borough, le_category
```

### 2.3 Borough list (all 33)
```python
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
```

### 2.4 Crime categories (all 9)
```python
CATEGORIES = [
    'Burglary', 'Criminal Damage', 'Drugs', 'Fraud or Forgery',
    'Other Notifiable Offences', 'Robbery', 'Sexual Offences',
    'Theft and Handling', 'Violence Against the Person'
]
```

---

## 3. App Structure

### 3.1 File structure
```
crime-dashboard/
├── app.py                  ← main Streamlit entry point
├── requirements.txt
├── data/
│   ├── model_ready_dataset.csv
│   ├── combined_crime_2008_2025.csv
│   ├── model_results.csv
│   ├── fairness_summary.csv
│   └── london_boroughs.geojson
└── README.md
```

### 3.2 requirements.txt
```
streamlit==1.32.0
pandas==2.1.0
numpy==1.26.0
scikit-learn==1.3.2
xgboost==2.0.3
plotly==5.18.0
folium==0.15.1
streamlit-folium==0.18.0
requests==2.31.0
```

### 3.3 Tab navigation
Use `st.tabs()` with exactly these four tab labels:
```python
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Project Overview",
    "🔮 Crime Forecast",
    "🗺️ Bias Map",
    "⚖️ Fairness Analysis"
])
```

---

## 4. Visual Design

### 4.1 Colour palette
Use this exact palette throughout. Set it in `.streamlit/config.toml`:

```toml
[theme]
primaryColor = "#1B3A6B"
backgroundColor = "#0F1923"
secondaryBackgroundColor = "#1A2535"
textColor = "#E8EDF5"
font = "sans serif"
```

| Token | Hex | Use |
|---|---|---|
| Navy | `#1B3A6B` | Primary — headers, buttons, accents |
| Dark BG | `#0F1923` | Page background |
| Card BG | `#1A2535` | Metric cards, containers |
| Green | `#2ECC71` | Positive metrics, success |
| Orange | `#E67E22` | Warning, per-capita failure |
| Red | `#E74C3C` | Negative bias, over-prediction |
| Teal | `#1ABC9C` | Weighted loss success |
| Light text | `#E8EDF5` | Body text |
| Muted text | `#8899AA` | Subtitles, labels |

### 4.2 Metric card style
Every key number should be in a styled metric card using `st.metric()` or custom HTML. Always use `st.columns()` to lay out 3-4 cards per row.

### 4.3 Chart style
All Plotly charts must use this template:
```python
layout = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#E8EDF5', family='Arial'),
    margin=dict(l=40, r=40, t=60, b=40),
)
```

---

## 5. Tab Specifications

---

### TAB 1 — Project Overview

**Purpose:** Give the assessor a 30-second summary of the entire dissertation. Static content, no interactivity required.

#### 5.1.1 Header section
```
Title:    London Crime Prediction Dashboard
Subtitle: Spatial-Temporal Forecasting with Fairness Evaluation
          BSc Computer Science — LSBU CSI-6-CSP — 2025/26
```

#### 5.1.2 Key stats bar — four `st.metric()` cards in one row
| Label | Value | Delta label |
|---|---|---|
| Total Observations | 36,971 | After gap bleed correction |
| London Boroughs | 33 | All boroughs covered |
| Best Model R² | 0.979 | Random Forest on 2023–2025 |
| Bias Reduction | 23.8% | Weighted loss resampling |

#### 5.1.3 Research questions — two-column layout
Left column header: **"Four Research Questions"**  
Right column header: **"Key Findings"**

Display as styled `st.info()` boxes or custom markdown. Content:

**Research Questions (left):**
1. Can historical spatial-temporal data predict crime volume at borough level?
2. Does the model exhibit systematic geographic bias across London boroughs?
3. Can fairness-aware techniques reduce bias without harming accuracy?
4. Are predictions temporally robust across a 7-year data gap?

**Key Findings (right):**
1. ✅ All three models achieve R² ≥ 0.987 on 2016 holdout
2. ✅ Disparity gap grew 64% from 2016 to 2023–2025 (temporal bias drift)
3. ✅ Weighted loss resampling: 23.8% bias reduction at <0.1% accuracy cost
4. ✅ XGBoost degrades to R²=0.951 on out-of-sample data; Random Forest holds at 0.979

#### 5.1.4 Data pipeline diagram
Use `st.markdown()` with a styled HTML/CSS flow diagram showing:
```
BigQuery (2008–2016)     UK Police API (2023–2025)
      ↓                           ↓
  Aggregation              Category Harmonisation
      ↓                           ↓
          Combined Dataset (40,169 rows)
                    ↓
          Gap Bleed Correction (−1,155 rows)
                    ↓
          Feature Engineering (9 features)
                    ↓
     Train (2008–2015) | Test1 (2016) | Test2 (2023–2025)
                    ↓
      Random Forest · Linear Regression · XGBoost
                    ↓
          Bias Analysis → Fairness Mitigation
```

Render this as a Plotly Sankey diagram or a simple HTML table with arrows. A styled markdown table with emojis is acceptable if Sankey is complex.

#### 5.1.5 Model performance table
Use `st.dataframe()` or `st.table()` to display the model results. Load from `model_results.csv`. Style the Random Forest Test2 row as the highlighted winner row using `pandas Styler`.

```python
def highlight_best(row):
    if 'RandomForest' in row['model'] and 'Test2' in row['model']:
        return ['background-color: #1B3A6B'] * len(row)
    return [''] * len(row)
```

---

### TAB 2 — Crime Forecast

**Purpose:** The centrepiece of the viva demo. User selects a borough, crime category, and target month — model returns a forecast.

**This tab must work end-to-end. It is the most important tab.**

#### 5.2.1 Sidebar inputs (use `st.sidebar` OR inline columns — inline preferred for demo)

Three inputs in a single row using `st.columns(3)`:

**Column 1 — Borough selector**
```python
borough = st.selectbox("Borough", BOROUGHS, index=BOROUGHS.index('Camden'))
```

**Column 2 — Crime category selector**
```python
category = st.selectbox("Crime Category", CATEGORIES, index=CATEGORIES.index('Theft and Handling'))
```

**Column 3 — Target month/year**
```python
# Two sub-columns
year = st.selectbox("Year", [2025, 2026], index=0)
month = st.selectbox("Month", list(range(1, 13)), 
                     format_func=lambda x: datetime(2024,x,1).strftime('%B'), index=0)
```

Then a full-width **"Generate Forecast"** button:
```python
st.button("🔮 Generate Forecast", type="primary", use_container_width=True)
```

#### 5.2.2 Forecast logic
When the button is pressed:

**Step 1 — Get the most recent 6 months of actual data** for the selected borough and category from `model_ready_dataset.csv`. Sort by year, month descending. Take the first 6 rows.

**Step 2 — Build the feature vector:**
```python
import numpy as np
from datetime import datetime

recent = df_filtered.sort_values(['year','month'], ascending=False).head(6)

lag_1 = recent.iloc[0]['total_crimes']
lag_3 = recent.iloc[2]['total_crimes'] if len(recent) >= 3 else lag_1
lag_6 = recent.iloc[5]['total_crimes'] if len(recent) >= 6 else lag_1
rolling_mean_3 = recent.head(3)['total_crimes'].mean()
rolling_mean_6 = recent.head(6)['total_crimes'].mean()
month_sin = np.sin(2 * np.pi * month / 12)
month_cos = np.cos(2 * np.pi * month / 12)
borough_enc = le_borough.transform([borough])[0]
category_enc = le_category.transform([category])[0]

X_pred = np.array([[lag_1, lag_3, lag_6, rolling_mean_3, rolling_mean_6,
                    month_sin, month_cos, borough_enc, category_enc]])
```

**Step 3 — Predict:**
```python
prediction = int(rf_model.predict(X_pred)[0])
```

**Step 4 — Calculate confidence interval (±15% of prediction):**
```python
lower = int(prediction * 0.85)
upper = int(prediction * 1.15)
```

Note in the UI: *"Confidence interval based on model RMSE of ±33 crimes"*

#### 5.2.3 Forecast result display
Show the result in a large, visually prominent card. Use custom HTML/CSS via `st.markdown()`:

```
┌─────────────────────────────────────────────────────┐
│  Forecast: Camden — Theft and Handling — May 2025   │
│                                                     │
│              🔮  547 crimes                         │
│           predicted next month                      │
│                                                     │
│    Range: 465 – 629  │  Model: Random Forest        │
│    Based on data through: [most recent month]       │
└─────────────────────────────────────────────────────┘
```

Below the card, show two columns:
- **Left:** A Plotly line chart showing the last 24 months of actual crime for that borough/category, with the forecast point plotted as a red dot at the end
- **Right:** A Plotly bar chart showing the same borough's crime across all 9 categories for the most recent month (context chart)

#### 5.2.4 Historical trend chart spec
```python
fig = go.Figure()

# Actual historical line
fig.add_trace(go.Scatter(
    x=historical['date'],
    y=historical['total_crimes'],
    mode='lines+markers',
    name='Historical',
    line=dict(color='#1ABC9C', width=2),
    marker=dict(size=4)
))

# Forecast point
fig.add_trace(go.Scatter(
    x=[forecast_date],
    y=[prediction],
    mode='markers',
    name='Forecast',
    marker=dict(color='#E74C3C', size=14, symbol='star')
))

# Confidence band
fig.add_trace(go.Scatter(
    x=[forecast_date, forecast_date],
    y=[lower, upper],
    mode='lines',
    line=dict(color='#E74C3C', width=2, dash='dash'),
    name='Confidence Range',
    showlegend=True
))

fig.update_layout(
    title=f'Crime Trend — {borough} — {category}',
    xaxis_title='Month',
    yaxis_title='Total Crimes',
    **chart_layout  # the dark theme layout dict from section 4.3
)
```

#### 5.2.5 Bias warning
After the forecast, show a conditional warning:

```python
# Load bias data computed earlier
HIGH_BIAS_BOROUGHS = ['Camden', 'City of London', 'Westminster', 'Kensington and Chelsea']

if borough in HIGH_BIAS_BOROUGHS:
    st.warning(f"""
    ⚠️ **Bias Notice — {borough}**  
    This borough was identified as having systematic prediction bias in our fairness analysis.  
    The model tends to **underpredict** crime here by an average of {bias_value:.1f} crimes/month.  
    Interpret this forecast with caution.
    """)
```

Bias values to hardcode:
```python
BIAS_VALUES = {
    'Camden': 13.94,
    'City of London': 7.78,
    'Westminster': 6.56,
    'Kensington and Chelsea': -4.62
}
```

---

### TAB 3 — Bias Map

**Purpose:** Show the assessor a choropleth map of London where each borough is coloured by its mean residual (bias). Interactive — hover to see borough name and bias value.

#### 5.3.1 Compute bias data
At app startup, compute per-borough mean residuals from `model_ready_dataset.csv`:

```python
@st.cache_data
def compute_bias(df):
    features = ['lag_1','lag_3','lag_6','rolling_mean_3','rolling_mean_6',
                'month_sin','month_cos','borough_enc','category_enc']
    
    train = df[df['year'] <= 2015]
    test2 = df[df['year'] >= 2023].copy()
    
    rf, le_b, le_c = train_model(df)  # reuse cached model
    
    test2['predicted'] = rf.predict(test2[features])
    test2['residual']  = test2['total_crimes'] - test2['predicted']
    
    bias = test2.groupby('borough')['residual'].mean().reset_index()
    bias.columns = ['borough', 'mean_residual']
    return bias
```

#### 5.3.2 Map implementation
Use **Plotly Choropleth with GeoJSON** (not Folium — Plotly integrates better with Streamlit dark theme):

```python
import plotly.express as px
import json

with open('data/london_boroughs.geojson') as f:
    geojson = json.load(f)

fig = px.choropleth_mapbox(
    bias_df,
    geojson=geojson,
    locations='borough',
    featureidkey='properties.name',  # adjust to match GeoJSON property key
    color='mean_residual',
    color_continuous_scale=[
        [0.0, '#E74C3C'],   # red = most overpredicted
        [0.5, '#2C3E50'],   # neutral dark
        [1.0, '#2ECC71'],   # green = most underpredicted
    ],
    color_continuous_midpoint=0,
    range_color=[-10, 15],
    mapbox_style='carto-darkmatter',
    zoom=9,
    center={'lat': 51.509, 'lon': -0.118},
    opacity=0.75,
    hover_name='borough',
    hover_data={'mean_residual': ':.2f'},
    labels={'mean_residual': 'Mean Residual'},
    title='Spatial Bias — Mean Residual per Borough (Test2: 2023–2025)'
)

fig.update_layout(
    height=550,
    margin=dict(l=0,r=0,t=40,b=0),
    paper_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#E8EDF5'),
    coloraxis_colorbar=dict(
        title='Mean Residual<br>(+ve = underpredict)',
        tickfont=dict(color='#E8EDF5')
    )
)
```

#### 5.3.3 Map controls — two columns below map
**Left column:** Dataset toggle
```python
period = st.radio("Test Period", ["2016 (Test1)", "2023–2025 (Test2)"], horizontal=True)
```
Recompute bias for the selected period and re-render the map.

**Right column:** Key insight callout
```python
st.metric("Disparity Gap — 2016", "11.30", delta=None)
st.metric("Disparity Gap — 2023–2025", "18.56", delta="+64% temporal drift", delta_color="inverse")
```

#### 5.3.4 Borough bias table
Below the map, show a `st.dataframe()` of the full borough bias table sorted by mean_residual, with conditional formatting:
- Green background for positive residuals (underpredicted)
- Red background for negative residuals (overpredicted)

```python
def colour_residual(val):
    if val > 2:
        return 'background-color: #1A3A2A; color: #2ECC71'
    elif val < -2:
        return 'background-color: #3A1A1A; color: #E74C3C'
    return ''

styled = bias_df.style.applymap(colour_residual, subset=['mean_residual'])
st.dataframe(styled, use_container_width=True)
```

---

### TAB 4 — Fairness Analysis

**Purpose:** Show all fairness findings in one place. Reproduces the key dissertation charts in interactive Plotly format.

#### 5.4.1 Section header
```
Heading:  Fairness Evaluation & Mitigation Results
Subtext:  Evaluating geographic equity in model predictions across London boroughs
```

#### 5.4.2 Three-metric summary row
```python
col1, col2, col3 = st.columns(3)
col1.metric("Baseline Disparity Gap", "18.56", "Before mitigation")
col2.metric("After Weighted Loss", "14.15", "−23.8% reduction", delta_color="inverse")
col3.metric("Accuracy Cost", "<0.1%", "RMSE: 32.83 → 33.00")
```

#### 5.4.3 Mitigation comparison chart
A grouped bar chart comparing the three approaches:

```python
approaches = ['Baseline\n(Raw Counts)', 'Per-Capita\nNormalisation', 'Weighted Loss\nResampling']
rmse_vals  = [32.83, 102.57, 33.00]
gap_vals   = [18.56, 341.24, 14.15]
r2_vals    = [0.979, 0.792, 0.978]
colors     = ['#1B3A6B', '#E74C3C', '#2ECC71']

# Left chart — RMSE comparison
fig_rmse = go.Figure([go.Bar(
    x=approaches, y=rmse_vals, marker_color=colors,
    text=[f'{v:.2f}' for v in rmse_vals], textposition='outside'
)])
fig_rmse.update_layout(title='RMSE by Approach', yaxis_title='RMSE', **chart_layout)

# Right chart — Disparity gap (exclude per-capita — use annotation instead)
fig_gap = go.Figure([go.Bar(
    x=['Baseline', 'Weighted Loss'],
    y=[18.56, 14.15],
    marker_color=['#E74C3C', '#2ECC71'],
    text=['18.56', '14.15'], textposition='outside'
)])
fig_gap.add_annotation(
    text="Per-Capita: 341.24<br>(excluded — scale distortion)",
    x=0.5, y=0.9, xref='paper', yref='paper',
    showarrow=False, font=dict(color='#E67E22', size=12),
    bgcolor='rgba(230,126,34,0.15)', bordercolor='#E67E22'
)
fig_gap.update_layout(title='Bias Disparity Gap', yaxis_title='Disparity Gap', **chart_layout)

col1, col2 = st.columns(2)
col1.plotly_chart(fig_rmse, use_container_width=True)
col2.plotly_chart(fig_gap, use_container_width=True)
```

#### 5.4.4 Per-capita failure explainer
Use `st.expander()`:
```python
with st.expander("❓ Why did per-capita normalisation fail?"):
    st.markdown("""
    Per-capita normalisation divides crime counts by borough resident population to produce 
    a rate per 10,000 residents. This technique assumes resident population is proportional 
    to crime exposure — which holds for most London boroughs.
    
    **The City of London breaks this assumption entirely.**
    
    | Borough | Resident Population | Monthly Crimes (avg) | Per-Capita Rate |
    |---|---|---|---|
    | City of London | **8,600** | ~180 | **2,093 per 10k** |
    | Westminster | 261,748 | ~520 | 199 per 10k |
    | Camden | 270,029 | ~400 | 148 per 10k |
    
    City of London has 8,600 registered residents but handles **~500,000 daily workers**.  
    Its per-capita crime rate becomes an extreme outlier that dominates the model's loss function,  
    causing RMSE to triple (32.83 → 102.57) and the disparity gap to explode (18.56 → 341.24).
    
    **Finding:** Standard fairness pre-processing techniques fail in mixed-use urban environments  
    where resident population does not proxy actual crime exposure. This is an original  
    contribution of this dissertation.
    """)
```

#### 5.4.5 Hotspot classifier results
Two columns side by side:

**Left — Test1 (2016):**
```python
st.metric("ROC-AUC", "0.998")
st.metric("Hotspot Recall", "1.00")
st.metric("Hotspot Precision", "0.70")
```

**Right — Test2 (2023–2025):**
```python
st.metric("ROC-AUC", "0.862", delta="-0.136 temporal degradation", delta_color="inverse")
st.metric("Hotspot Recall", "0.31", delta="-0.69 missed hotspots", delta_color="inverse")
st.metric("Hotspot Precision", "1.00", delta="No false alarms")
```

Below, add a callout box:
```python
st.info("""
**TPR Disparity Gap: 0.667**  
The classifier detects hotspots in high-volume boroughs (Camden TPR=0.667) but completely 
misses hotspot events in lower-volume outer boroughs (TPR=0.000).  
This reveals a severe spatial equity issue that aggregate accuracy metrics conceal.
""")
```

---

## 6. App Startup Sequence

The `app.py` file should follow this exact startup order:

```python
# 1. Page config — must be FIRST st call
st.set_page_config(
    page_title="London Crime Prediction",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 2. Inject custom CSS
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# 3. Load data (cached)
df_model    = load_model_data()       # model_ready_dataset.csv
df_combined = load_combined_data()    # combined_crime_2008_2025.csv

# 4. Train model (cached — runs once)
rf_model, le_borough, le_category = train_model(df_model)

# 5. Precompute bias (cached)
bias_df = compute_bias(df_model, rf_model, le_borough, le_category)

# 6. Render header
render_header()

# 7. Render tabs
tab1, tab2, tab3, tab4 = st.tabs([...])
with tab1: render_overview(df_combined)
with tab2: render_forecast(df_model, rf_model, le_borough, le_category, bias_df)
with tab3: render_bias_map(bias_df)
with tab4: render_fairness()
```

---

## 7. Custom CSS

Inject this at startup for consistent dark styling:

```python
CUSTOM_CSS = """
<style>
    /* Main background */
    .stApp { background-color: #0F1923; }
    
    /* Tab styling */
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
    
    /* Metric cards */
    [data-testid="metric-container"] {
        background-color: #1A2535;
        border: 1px solid #2A3F5F;
        border-radius: 10px;
        padding: 16px;
    }
    [data-testid="stMetricLabel"] { color: #8899AA !important; }
    [data-testid="stMetricValue"] { color: #E8EDF5 !important; font-size: 2rem !important; }
    
    /* Forecast result card */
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
    
    /* Section headers */
    h1, h2, h3 { color: #E8EDF5 !important; }
    
    /* DataFrames */
    .stDataFrame { border-radius: 8px; overflow: hidden; }
    
    /* Buttons */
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
    
    /* Info/warning boxes */
    .stAlert { border-radius: 8px; }
    
    /* Select boxes */
    .stSelectbox > div > div {
        background-color: #1A2535 !important;
        border-color: #2A3F5F !important;
        color: #E8EDF5 !important;
    }
</style>
"""
```

---

## 8. Deployment Instructions

### 8.1 GitHub repo setup
```bash
# In your project folder
git init
git add .
git commit -m "Initial commit — London Crime Prediction Dashboard"
git remote add origin https://github.com/YOUR_USERNAME/crime-dashboard.git
git push -u origin main
```

### 8.2 Streamlit Cloud deployment
1. Go to `share.streamlit.io`
2. Sign in with GitHub
3. Click "New app"
4. Select your repo, branch `main`, file `app.py`
5. Click "Deploy"
6. Wait ~2 minutes — your app will be live at `https://YOUR_USERNAME-crime-dashboard-app-XXXXX.streamlit.app`

### 8.3 secrets / API keys
This app needs **no API keys**. All data is loaded from local CSV files. No `.streamlit/secrets.toml` needed.

### 8.4 GeoJSON note
If the GeoJSON `featureidkey` does not match your borough names exactly, you will need to check the property names:
```python
import json
with open('data/london_boroughs.geojson') as f:
    gj = json.load(f)
# Print first feature's properties to find the right key
print(gj['features'][0]['properties'])
```
Common keys: `'name'`, `'NAME'`, `'lad11nm'`, `'Borough'`. Adjust `featureidkey` accordingly.

---

## 9. Viva Demo Script (2 minutes)

When presenting Tab 2 to the assessor:

> *"Let me show you the live forecasting tool. I'll select Camden — our most underpredicted borough — and Theft and Handling, the highest-volume crime category. Target month May 2025. [click Generate Forecast] The model predicts 547 crimes, with a confidence range of 465 to 629. You can see the historical trend here — the forecast extends the pattern forward. Notice the bias warning — our fairness analysis identified Camden as systematically underpredicted, so we surface that directly in the interface so any user is aware of the model's limitations."*

When presenting Tab 3:

> *"This is the spatial bias map. Green boroughs are underpredicted — the model underestimates crime there. Red boroughs are overpredicted. You can clearly see the central London cluster — Camden, Westminster, City of London — are the most underpredicted. If you switch to the 2016 period, the pattern is different and less severe. The disparity gap grew from 11.30 to 18.56 between these two periods — that's our temporal bias drift finding."*

---

## 10. Acceptance Criteria

Before the viva, verify every item below works:

- [ ] App loads without errors in under 5 seconds
- [ ] All four tabs render correctly
- [ ] Forecast tab: selecting any borough + category + month produces a prediction
- [ ] Forecast tab: bias warning appears for Camden, City of London, Westminster, Kensington and Chelsea
- [ ] Forecast tab: historical trend chart renders with the forecast point
- [ ] Bias map: choropleth renders with all 33 boroughs coloured
- [ ] Bias map: hovering over a borough shows its name and residual value
- [ ] Bias map: switching between 2016 and 2023-2025 updates the colours
- [ ] Fairness tab: all three metric cards show correct values
- [ ] Fairness tab: per-capita expander opens and displays the table
- [ ] App is deployed to Streamlit Cloud and accessible via public URL
- [ ] URL works on the lab machine browser without any login

---

*End of PRD — London Crime Prediction Dashboard v1.0*
