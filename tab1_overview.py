import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from constants import CHART_LAYOUT, MODEL_RESULTS


def highlight_best(row):
    """Highlight Random Forest Test2 row as the primary result."""
    model_col = str(row.get('Model', ''))
    if 'Random Forest' in model_col and 'Test2' in model_col:
        return ['background-color: #1B3A6B; color: #2ECC71'] * len(row)
    return [''] * len(row)


def _build_timeline() -> go.Figure:
    """Dataset timeline — BigQuery era, gap, API era."""
    fig = go.Figure()

    # BigQuery era bar
    fig.add_trace(go.Bar(
        x=[2008], y=[1],
        width=[8],
        base=0,
        marker_color='#1B3A6B',
        name='BigQuery (2008–2016)',
        hovertemplate='BigQuery era: 2008–2016<extra></extra>',
        orientation='v',
        offset=0,
    ))

    # Gap bar
    fig.add_trace(go.Bar(
        x=[2017], y=[1],
        width=[6],
        base=0,
        marker_color='#3A2A1A',
        marker_pattern_shape='/',
        name='Data Gap (2017–2022)',
        hovertemplate='Data gap: 2017–2022 (no collection)<extra></extra>',
        orientation='v',
        offset=0,
    ))

    # API era bar
    fig.add_trace(go.Bar(
        x=[2023], y=[1],
        width=[3],
        base=0,
        marker_color='#1A3A2A',
        name='UK Police API (2023–2025)',
        hovertemplate='UK Police API era: 2023–2025<extra></extra>',
        orientation='v',
        offset=0,
    ))

    # Annotation lines
    for x, label, colour in [
        (2008, 'Train\n(2008–2015)', '#1ABC9C'),
        (2016, 'Test1\n(2016)',      '#F39C12'),
        (2023, 'Test2\n(2023–25)',   '#E74C3C'),
    ]:
        fig.add_vline(x=x, line_dash='dash', line_color=colour, line_width=1.5)
        fig.add_annotation(
            x=x, y=1.05, yref='paper',
            text=label,
            showarrow=False,
            font=dict(color=colour, size=11),
            xanchor='center',
        )

    fig.update_layout(
        title='Dataset Timeline',
        xaxis=dict(
            tickvals=list(range(2008, 2026, 2)),
            ticktext=[str(y) for y in range(2008, 2026, 2)],
            title='Year',
        ),
        yaxis=dict(visible=False),
        barmode='overlay',
        height=200,
        showlegend=True,
        legend=dict(
            orientation='h',
            x=0, y=-0.4,
            font=dict(color='#E8EDF5', size=11),
            bgcolor='rgba(0,0,0,0)',
        ),
        margin=dict(l=40, r=40, t=60, b=80),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#E8EDF5', family='Arial'),
    )
    return fig


def render_overview(df_combined):
    st.markdown("## 📋 Project Overview")
    st.markdown(
        "<p style='color:#8899AA;font-size:1.1rem;'>Spatial-Temporal Forecasting with Fairness Evaluation · "
        "BSc Computer Science — LSBU CSI-6-CSP — 2025/26</p>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    # ── Key stats bar ──────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Observations", "36,971",  "After gap bleed correction")
    c2.metric("London Boroughs",    "33",       "All boroughs covered")
    c3.metric("Best Model R²",      "0.979",    "Random Forest on 2023–2025")
    c4.metric("Bias Reduction",     "23.8%",    "Weighted loss resampling")

    st.markdown("---")

    # ── Dataset timeline chart ────────────────────────────────────────────────
    st.markdown("### 📅 Dataset Timeline")
    st.plotly_chart(_build_timeline(), use_container_width=True)

    st.markdown("---")

    # ── Research questions & findings ─────────────────────────────────────────
    left, right = st.columns(2)

    with left:
        st.markdown("### 🔬 Four Research Questions")
        with st.expander("RQ1 — Predictive power"):
            st.markdown("Can historical spatial-temporal data predict crime volume at borough level with sufficient accuracy for operational use?")
        with st.expander("RQ2 — Geographic bias"):
            st.markdown("Does the trained model exhibit systematic geographic bias across London boroughs, and how does this manifest spatially?")
        with st.expander("RQ3 — Fairness mitigation"):
            st.markdown("Can fairness-aware training techniques reduce geographic bias without materially harming predictive accuracy?")
        with st.expander("RQ4 — Temporal robustness"):
            st.markdown("Are predictions temporally robust when applied across a 7-year data gap (2016 → 2023)?")

    with right:
        st.markdown("### 💡 Key Findings")
        st.success(
            "✅ All three models achieve R² ≥ 0.987 on 2016 holdout\n\n"
            "✅ Disparity gap grew 64% from 2016 to 2023–2025 (temporal bias drift)\n\n"
            "✅ Weighted loss resampling: 23.8% bias reduction at <0.1% accuracy cost\n\n"
            "✅ XGBoost degrades to R²=0.951 on out-of-sample; Random Forest holds at 0.979"
        )

    st.markdown("---")

    # ── Data pipeline diagram ─────────────────────────────────────────────────
    st.markdown("### 🔄 Data Pipeline")
    st.markdown("""
<div class="pipeline-box">
  <div style="display:flex;justify-content:center;gap:80px;margin-bottom:4px;">
    <span class="pipeline-node">BigQuery (2008–2016)</span>
    <span class="pipeline-node">UK Police API (2023–2025)</span>
  </div>
  <div style="display:flex;justify-content:center;gap:80px;">
    <span class="pipeline-arrow">↓</span>
    <span class="pipeline-arrow">↓</span>
  </div>
  <div style="display:flex;justify-content:center;gap:40px;margin-bottom:4px;">
    <span class="pipeline-node">Aggregation</span>
    <span class="pipeline-node">Category Harmonisation</span>
  </div>
  <div style="text-align:center;">
    <span class="pipeline-arrow" style="font-size:1.8rem;">↘ &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; ↙</span>
  </div>
  <div style="text-align:center;margin-bottom:4px;">
    <span class="pipeline-node">Combined Dataset (40,169 rows)</span>
  </div>
  <div style="text-align:center;"><span class="pipeline-arrow">↓</span></div>
  <div style="text-align:center;margin-bottom:4px;">
    <span class="pipeline-node">Gap Bleed Correction (−1,155 rows → 36,971)</span>
  </div>
  <div style="text-align:center;"><span class="pipeline-arrow">↓</span></div>
  <div style="text-align:center;margin-bottom:4px;">
    <span class="pipeline-node">Feature Engineering — 9 features (lags, rolling means, cyclical encoding)</span>
  </div>
  <div style="text-align:center;"><span class="pipeline-arrow">↓</span></div>
  <div style="display:flex;justify-content:center;gap:16px;margin-bottom:4px;">
    <span class="pipeline-node">Train (2008–2015)</span>
    <span class="pipeline-node">Test1 (2016)</span>
    <span class="pipeline-node">Test2 (2023–2025)</span>
  </div>
  <div style="text-align:center;"><span class="pipeline-arrow">↓</span></div>
  <div style="display:flex;justify-content:center;gap:16px;margin-bottom:4px;">
    <span class="pipeline-node">Random Forest</span>
    <span class="pipeline-node">Linear Regression</span>
    <span class="pipeline-node">XGBoost</span>
  </div>
  <div style="text-align:center;"><span class="pipeline-arrow">↓</span></div>
  <div style="display:flex;justify-content:center;gap:16px;">
    <span class="pipeline-node">Bias Analysis</span>
    <span class="pipeline-node" style="background-color:#1A3A2A;">→ Fairness Mitigation</span>
  </div>
</div>
""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Model performance table ───────────────────────────────────────────────
    st.markdown("### 📊 Model Performance Summary")

    # Build from MODEL_RESULTS constants — never from a missing CSV
    rows = []
    for model_name, metrics in MODEL_RESULTS.items():
        rows.append({
            'Model':      f'{model_name} — Test1 (2016)',
            'R²':         metrics['test1_r2'],
            'RMSE':       metrics['test1_rmse'],
            'Test Set':   'Test1 (2016)',
        })
        rows.append({
            'Model':      f'{model_name} — Test2 (2023–2025)',
            'R²':         metrics['test2_r2'],
            'RMSE':       metrics['test2_rmse'],
            'Test Set':   'Test2 (2023–2025)',
        })

    results_df = pd.DataFrame(rows)

    # Try to load a real CSV on top — override if available
    try:
        csv_df = pd.read_csv('data/model_results.csv')
        styled = csv_df.style.apply(highlight_best, axis=1)
        st.dataframe(styled, use_container_width=True)
    except FileNotFoundError:
        styled = results_df.style.apply(highlight_best, axis=1)
        st.dataframe(styled, use_container_width=True)

    st.markdown("---")

    # ── Raw dataset summary ───────────────────────────────────────────────────
    if df_combined is not None:
        st.markdown("### 📁 Raw Dataset Summary")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Raw Records", f"{len(df_combined):,}")
        if 'borough' in df_combined.columns:
            c2.metric("Unique Boroughs", df_combined['borough'].nunique())
        if 'year' in df_combined.columns:
            c3.metric("Year Range", f"{df_combined['year'].min()}–{df_combined['year'].max()}")
