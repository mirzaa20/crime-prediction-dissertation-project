import streamlit as st
import plotly.graph_objects as go
from constants import CHART_LAYOUT, FEATURE_IMPORTANCE


def render_fairness():
    st.markdown("## ⚖️ Fairness Evaluation & Mitigation Results")
    st.markdown(
        "<p style='color:#8899AA;'>Evaluating geographic equity in model predictions across London boroughs</p>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    # ── Three-metric summary ──────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    col1.metric("Baseline Disparity Gap", "18.56", "Before mitigation")
    col2.metric("After Weighted Loss",    "14.15", "−23.8% reduction", delta_color="inverse")
    col3.metric("Accuracy Cost",          "<0.1%", "RMSE: 32.83 → 33.00")

    st.markdown("---")

    # ── Feature importance horizontal bar chart ───────────────────────────────
    st.markdown("### 🔑 Feature Importance (Random Forest)")

    fi_items   = sorted(FEATURE_IMPORTANCE.items(), key=lambda x: x[1])
    fi_labels  = [k for k, _ in fi_items]
    fi_values  = [v for _, v in fi_items]
    fi_colours = [
        '#E74C3C' if label == 'Rolling Mean 3' else '#1B3A6B'
        for label in fi_labels
    ]

    fig_fi = go.Figure(go.Bar(
        x=fi_values,
        y=fi_labels,
        orientation='h',
        marker_color=fi_colours,
        text=[f'{v:.4f}' for v in fi_values],
        textposition='outside',
        textfont=dict(color='#E8EDF5'),
    ))
    fig_fi.add_annotation(
        x=FEATURE_IMPORTANCE['Rolling Mean 3'],
        y='Rolling Mean 3',
        text="  ← Dominates (79.67%)",
        showarrow=False,
        font=dict(color='#E74C3C', size=12),
        xanchor='left',
    )
    fig_fi.update_layout(
        title='Feature Importance — Random Forest Regressor',
        xaxis_title='Importance Score',
        yaxis_title='',
        height=380,
        xaxis=dict(range=[0, 0.95]),
        **CHART_LAYOUT
    )
    st.plotly_chart(fig_fi, use_container_width=True)

    st.caption(
        "Rolling Mean 3 accounts for 79.67% of predictive power, confirming that "
        "recent crime momentum is the dominant signal. Borough encodes only 0.14% — "
        "limiting the model's ability to capture borough-specific structural differences."
    )

    st.markdown("---")

    # ── Mitigation comparison charts ─────────────────────────────────────────
    st.markdown("### 📊 Mitigation Approach Comparison")

    approaches = ['Baseline\n(Raw Counts)', 'Per-Capita\nNormalisation', 'Weighted Loss\nResampling']
    rmse_vals  = [32.83, 102.57, 33.00]
    gap_vals   = [18.56, 341.24, 14.15]
    r2_vals    = [0.979, 0.792, 0.978]
    colors     = ['#1B3A6B', '#E74C3C', '#2ECC71']

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        # Dual-axis: RMSE bars + R² line overlay
        fig_dual = go.Figure()

        fig_dual.add_trace(go.Bar(
            x=approaches,
            y=rmse_vals,
            name='RMSE',
            marker_color=colors,
            text=[f'{v:.2f}' for v in rmse_vals],
            textposition='outside',
            textfont=dict(color='#E8EDF5'),
            yaxis='y1',
        ))

        fig_dual.add_trace(go.Scatter(
            x=approaches,
            y=r2_vals,
            name='R²',
            mode='lines+markers+text',
            line=dict(color='#F39C12', width=3),
            marker=dict(size=10, color='#F39C12'),
            text=[f'R²={v:.3f}' for v in r2_vals],
            textposition='top center',
            textfont=dict(color='#F39C12'),
            yaxis='y2',
        ))

        fig_dual.update_layout(
            title='RMSE (bars) vs R² (line) by Approach',
            yaxis=dict(
                title=dict(text='RMSE', font=dict(color='#E8EDF5')),
                range=[0, 130],
                tickfont=dict(color='#E8EDF5'),
            ),
            yaxis2=dict(
                title=dict(text='R²', font=dict(color='#F39C12')),
                range=[0, 1.1],
                overlaying='y',
                side='right',
                tickfont=dict(color='#F39C12'),
                showgrid=False,
            ),
            legend=dict(
                x=0.01, y=0.99,
                bgcolor='rgba(26,37,53,0.8)',
                font=dict(color='#E8EDF5'),
            ),
            **CHART_LAYOUT
        )
        st.plotly_chart(fig_dual, use_container_width=True)

    with chart_col2:
        # Bias disparity gap — exclude per-capita from bars (annotate instead)
        fig_gap = go.Figure(go.Bar(
            x=['Baseline', 'Weighted Loss'],
            y=[18.56, 14.15],
            marker_color=['#E74C3C', '#2ECC71'],
            text=['18.56', '14.15'],
            textposition='outside',
            textfont=dict(color='#E8EDF5'),
        ))
        fig_gap.add_annotation(
            text="Per-Capita: 341.24<br>(excluded — scale distortion)",
            x=0.5, y=0.9, xref='paper', yref='paper',
            showarrow=False,
            font=dict(color='#E67E22', size=12),
            bgcolor='rgba(230,126,34,0.15)',
            bordercolor='#E67E22',
            borderwidth=1,
            borderpad=6,
        )
        fig_gap.update_layout(
            title='Bias Disparity Gap — Baseline vs Weighted Loss',
            yaxis_title='Disparity Gap',
            yaxis=dict(range=[0, 24]),
            **CHART_LAYOUT
        )
        st.plotly_chart(fig_gap, use_container_width=True)

    st.markdown("---")

    # ── Per-capita failure explainer ──────────────────────────────────────────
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

    st.markdown("---")

    # ── Hotspot classifier results ────────────────────────────────────────────
    st.markdown("### 🎯 Hotspot Classifier Performance")

    hs_left, hs_right = st.columns(2)

    with hs_left:
        st.markdown("#### 📅 Test1 — 2016 (In-Sample)")
        st.metric("ROC-AUC",           "0.998")
        st.metric("Hotspot Recall",    "1.00")
        st.metric("Hotspot Precision", "0.70")

    with hs_right:
        st.markdown("#### 📅 Test2 — 2023–2025 (Out-of-Sample)")
        st.metric("ROC-AUC",           "0.862", delta="-0.136 temporal degradation", delta_color="inverse")
        st.metric("Hotspot Recall",    "0.31",  delta="-0.69 missed hotspots",       delta_color="inverse")
        st.metric("Hotspot Precision", "1.00",  delta="No false alarms")

    st.info("""
**TPR Disparity Gap: 0.667**  
The classifier detects hotspots in high-volume boroughs (Camden TPR=0.667) but completely  
misses hotspot events in lower-volume outer boroughs (TPR=0.000).  
This reveals a severe spatial equity issue that aggregate accuracy metrics conceal.
""")

    st.markdown("---")

    # ── Ethical implications ──────────────────────────────────────────────────
    with st.expander("🧭 Ethical Implications"):
        st.markdown("""
**Deployment risks of a spatially biased model:**

- **Over-policing risk** — boroughs where the model systematically underpredicts may receive
  disproportionate police resources if predictions are used naively for resource allocation.

- **Under-policing risk** — outer boroughs where the classifier misses hotspots (Recall=0.31)
  may receive insufficient patrol coverage, leaving communities under-served.

- **Feedback loops** — deploying a biased model creates self-reinforcing data collection patterns;
  more policing → more recorded crime → model learns to predict more crime for those areas.

- **Transparency obligation** — any operational use of this model must be accompanied by
  disclosure of the spatial bias metrics documented in this dissertation.

**Recommended safeguards before operational deployment:**
1. Apply weighted loss resampling (documented in Chapter 4)
2. Publish per-borough bias metrics alongside all predictions
3. Conduct annual bias audits as new data becomes available
4. Supplement model output with community-level contextual knowledge
""")

    # ── Summary take-away ─────────────────────────────────────────────────────
    st.markdown("### 🏁 Conclusion")
    st.success("""
**Weighted loss resampling** is the recommended mitigation strategy:
- ✅ Reduces disparity gap by **23.8%** (18.56 → 14.15)
- ✅ Maintains near-identical accuracy (RMSE: 32.83 → 33.00, R²: 0.979 → 0.978)
- ✅ Does not require external demographic data
- ✅ Robust to the City of London outlier effect that breaks per-capita normalisation
""")
