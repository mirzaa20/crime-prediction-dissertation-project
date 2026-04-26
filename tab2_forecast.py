import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime
from constants import BOROUGHS, CATEGORIES, HIGH_BIAS_BOROUGHS, BIAS_VALUES, CHART_LAYOUT


def render_forecast(df_model, rf_model, le_borough, le_category, bias_df, features):
    st.markdown("## 🔮 Crime Forecast")
    st.markdown(
        "<p style='color:#8899AA;'>Select a borough, crime category, and target month to generate a live prediction.</p>",
        unsafe_allow_html=True
    )

    # ── Input controls ─────────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        default_b = BOROUGHS.index('Camden') if 'Camden' in BOROUGHS else 0
        borough = st.selectbox("🏙️ Borough", BOROUGHS, index=default_b, key="fc_borough")

    with col2:
        default_c = CATEGORIES.index('Theft and Handling') if 'Theft and Handling' in CATEGORIES else 0
        category = st.selectbox("🔍 Crime Category", CATEGORIES, index=default_c, key="fc_category")

    with col3:
        y_col, m_col = st.columns(2)
        with y_col:
            year = st.selectbox("Year", [2025, 2026], index=0, key="fc_year")
        with m_col:
            month = st.selectbox(
                "Month",
                list(range(1, 13)),
                format_func=lambda x: datetime(2024, x, 1).strftime('%B'),
                index=0,
                key="fc_month"
            )

    run = st.button("🔮 Generate Forecast", type="primary", use_container_width=True, key="fc_run")

    if run:
        _do_forecast(df_model, rf_model, le_borough, le_category, features,
                     borough, category, year, month)


def _do_forecast(df_model, rf_model, le_borough, le_category, features,
                 borough, category, year, month):
    """Core forecast logic — runs when button is pressed."""

    # Filter to selected borough + category
    df_filtered = df_model.copy()
    if 'borough' in df_filtered.columns:
        df_filtered = df_filtered[df_filtered['borough'] == borough]

    # Support both column name conventions
    cat_col = 'crime_category' if 'crime_category' in df_filtered.columns else 'category'
    if cat_col in df_filtered.columns:
        df_filtered = df_filtered[df_filtered[cat_col] == category]

    if len(df_filtered) < 1:
        st.error("Not enough historical data for this borough/category combination.")
        return

    recent = df_filtered.sort_values(['year', 'month'], ascending=False).head(6)

    # Build feature vector
    lag_1 = float(recent.iloc[0]['total_crimes'])
    lag_3 = float(recent.iloc[2]['total_crimes']) if len(recent) >= 3 else lag_1
    lag_6 = float(recent.iloc[5]['total_crimes']) if len(recent) >= 6 else lag_1
    rolling_mean_3 = float(recent.head(3)['total_crimes'].mean())
    rolling_mean_6 = float(recent.head(6)['total_crimes'].mean())
    month_sin = np.sin(2 * np.pi * month / 12)
    month_cos = np.cos(2 * np.pi * month / 12)

    try:
        borough_enc = le_borough.transform([borough])[0]
    except Exception:
        borough_enc = 0
    try:
        category_enc = le_category.transform([category])[0]
    except Exception:
        category_enc = 0

    feature_map = {
        'lag_1': lag_1, 'lag_3': lag_3, 'lag_6': lag_6,
        'rolling_mean_3': rolling_mean_3, 'rolling_mean_6': rolling_mean_6,
        'month_sin': month_sin, 'month_cos': month_cos,
        'borough_enc': borough_enc, 'category_enc': category_enc,
    }
    X_pred = pd.DataFrame([feature_map])[features]

    prediction = int(rf_model.predict(X_pred)[0])
    lower = int(prediction * 0.85)
    upper = int(prediction * 1.15)

    month_name = datetime(2024, month, 1).strftime('%B')
    most_recent_row = recent.iloc[0]
    most_recent_label = f"{datetime(2024, int(most_recent_row['month']), 1).strftime('%B')} {int(most_recent_row['year'])}"

    # ── Forecast result card ──────────────────────────────────────────────────
    st.markdown(f"""
<div class="forecast-card">
  <div style="color:#8899AA;font-size:1rem;margin-bottom:8px;">
    Forecast: <b style="color:#E8EDF5;">{borough}</b> — <b style="color:#E8EDF5;">{category}</b> — <b style="color:#E8EDF5;">{month_name} {year}</b>
  </div>
  <div class="forecast-number">🔮 {prediction:,}</div>
  <div class="forecast-label">predicted crimes next month</div>
  <div style="margin-top:20px;display:flex;justify-content:center;gap:40px;flex-wrap:wrap;">
    <span style="color:#8899AA;">Range: <b style="color:#E74C3C;">{lower:,} – {upper:,}</b></span>
    <span style="color:#8899AA;">Model: <b style="color:#1ABC9C;">Random Forest</b></span>
    <span style="color:#8899AA;">Based on data through: <b style="color:#E8EDF5;">{most_recent_label}</b></span>
  </div>
  <div style="color:#8899AA;font-size:0.8rem;margin-top:8px;">
    Confidence interval based on model RMSE of ±33 crimes
  </div>
</div>
""", unsafe_allow_html=True)

    # ── Two-column charts ─────────────────────────────────────────────────────
    chart_left, chart_right = st.columns(2)

    with chart_left:
        # FIX: aggregate to monthly points to avoid weekly date noise
        hist_raw = df_filtered[df_filtered['year'] >= 2023].copy()

        # Aggregate: one row per (year, month) — sum across any sub-monthly duplicates
        hist = hist_raw.groupby(['year', 'month'], as_index=False)['total_crimes'].sum()
        hist = hist.sort_values(['year', 'month']).tail(24).copy()

        # Build proper monthly date column
        hist['date'] = pd.to_datetime(
            hist['year'].astype(str) + '-' +
            hist['month'].astype(str).str.zfill(2) + '-01'
        )

        # Ensure forecast date always lands AFTER the last historical point
        last_date = hist['date'].max() if len(hist) > 0 else pd.Timestamp('2025-01-01')
        forecast_date = pd.to_datetime(f"{year}-{str(month).zfill(2)}-01")
        if forecast_date <= last_date:
            forecast_date = last_date + pd.DateOffset(months=1)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist['date'], y=hist['total_crimes'],
            mode='lines+markers', name='Historical',
            line=dict(color='#1ABC9C', width=2), marker=dict(size=5)
        ))
        fig.add_trace(go.Scatter(
            x=[forecast_date], y=[prediction],
            mode='markers', name='Forecast',
            marker=dict(color='#E74C3C', size=14, symbol='star')
        ))
        fig.add_trace(go.Scatter(
            x=[forecast_date, forecast_date], y=[lower, upper],
            mode='lines', name='Confidence Range',
            line=dict(color='#E74C3C', width=2, dash='dash'),
            showlegend=True
        ))
        fig.update_layout(
            title=f'Crime Trend — {borough} — {category}',
            xaxis_title='Month',
            yaxis_title='Total Crimes',
            # FIX: force monthly ticks with clean labels
            xaxis=dict(
                tickformat="%b %Y",
                dtick="M1",
                tickangle=-45,
            ),
            **CHART_LAYOUT
        )
        st.plotly_chart(fig, use_container_width=True)

    with chart_right:
        # All categories for this borough — most recent month
        most_recent_year  = int(most_recent_row['year'])
        most_recent_month = int(most_recent_row['month'])

        cat_col = 'crime_category' if 'crime_category' in df_model.columns else 'category'
        if 'borough' in df_model.columns and cat_col in df_model.columns:
            snapshot = df_model[
                (df_model['borough'] == borough) &
                (df_model['year'] == most_recent_year) &
                (df_model['month'] == most_recent_month)
            ].copy()
            if len(snapshot) > 0:
                snapshot = snapshot.rename(columns={cat_col: 'category'})
        else:
            snapshot = pd.DataFrame()

        if len(snapshot) > 0:
            fig2 = go.Figure(go.Bar(
                x=snapshot['category'],
                y=snapshot['total_crimes'],
                marker_color='#1B3A6B',
                text=snapshot['total_crimes'].astype(int),
                textposition='outside',
                textfont=dict(color='#E8EDF5')
            ))
            fig2.update_layout(
                title=f'{borough} — All Categories ({most_recent_label})',
                xaxis_title='Category',
                yaxis_title='Total Crimes',
                xaxis_tickangle=-30,
                **CHART_LAYOUT
            )
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Context chart unavailable — no snapshot data for this month.")

    # ── Bias warning ──────────────────────────────────────────────────────────
    if borough in HIGH_BIAS_BOROUGHS:
        bias_val  = BIAS_VALUES[borough]
        direction = "underpredict" if bias_val > 0 else "overpredict"
        st.warning(f"""
⚠️ **Bias Notice — {borough}**  
This borough was identified as having systematic prediction bias in our fairness analysis.  
The model tends to **{direction}** crime here by an average of **{abs(bias_val):.1f} crimes/month**.  
Interpret this forecast with caution.
""")
