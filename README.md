# London Crime Prediction Dashboard

**BSc Computer Science — LSBU CSI-6-CSP — 2025/26**  
*Spatial-Temporal Crime Prediction with Fairness Evaluation across London Boroughs*

---

## Quick Start (Local)

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data Files Required

Place these files in the `data/` folder **before** running the app:

| File | Source | Size |
|---|---|---|
| `model_ready_dataset.csv` | Google Drive (shared) | 36,971 rows |
| `combined_crime_2008_2025.csv` | Google Drive (shared) | 40,169 rows |
| `model_results.csv` | Google Drive (shared) | 6 rows |
| `fairness_summary.csv` | Google Drive (shared) | 3 rows |
| `london_boroughs.geojson` | Download below | Borough polygons |

### Download GeoJSON

```bash
curl -L "https://raw.githubusercontent.com/radoi/datajournalism-resources/master/json-files/london_boroughs_dl.json" -o data/london_boroughs.geojson
```

Or in PowerShell:

```powershell
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/radoi/datajournalism-resources/master/json-files/london_boroughs_dl.json" -OutFile "data\london_boroughs.geojson"
```

## File Structure

```
project/
├── app.py                  ← Streamlit entry point
├── constants.py            ← Shared constants, CSS, chart layout
├── data_utils.py           ← Data loading + model training functions
├── tab1_overview.py        ← Tab 1: Project Overview
├── tab2_forecast.py        ← Tab 2: Crime Forecast
├── tab3_bias_map.py        ← Tab 3: Spatial Bias Map
├── tab4_fairness.py        ← Tab 4: Fairness Analysis
├── requirements.txt
├── .streamlit/
│   └── config.toml         ← Dark theme config
└── data/
    ├── model_ready_dataset.csv
    ├── combined_crime_2008_2025.csv
    ├── model_results.csv
    ├── fairness_summary.csv
    └── london_boroughs.geojson
```

## Deployment (Streamlit Community Cloud)

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Sign in with GitHub → **New app**
4. Select repo, branch `main`, file `app.py`
5. Click **Deploy** — live in ~2 minutes

> **No API keys needed.** All data is loaded from local CSV files.

## Dataset Notes

- `borough_enc` and `category_enc` columns must exist in `model_ready_dataset.csv`  
  OR `borough` / `category` text columns must be present (the app will encode them automatically).
- The model trains in under 10 seconds on first load, then is cached for the session.
- GeoJSON property key for borough names is auto-detected (checks `name`, `NAME`, `lad11nm`, etc.).
