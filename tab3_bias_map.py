import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from data_utils import compute_bias
from constants import CHART_LAYOUT, BOROUGH_BIAS_TEST2

# ── Hardcoded borough centroids (WGS84) ───────────────────────────────────────
BOROUGH_COORDS = {
    'Barking and Dagenham':   (51.5364, 0.0798),
    'Barnet':                 (51.6252, -0.1517),
    'Bexley':                 (51.4549, 0.1505),
    'Brent':                  (51.5588, -0.2817),
    'Bromley':                (51.4039, 0.0198),
    'Camden':                 (51.5290, -0.1255),
    'City of London':         (51.5155, -0.0922),
    'Croydon':                (51.3714, -0.0977),
    'Ealing':                 (51.5130, -0.3089),
    'Enfield':                (51.6523, -0.0806),
    'Greenwich':              (51.4892, 0.0648),
    'Hackney':                (51.5450, -0.0553),
    'Hammersmith and Fulham': (51.4927, -0.2339),
    'Haringey':               (51.5906, -0.1110),
    'Harrow':                 (51.5898, -0.3346),
    'Havering':               (51.5779, 0.2120),
    'Hillingdon':             (51.5441, -0.4760),
    'Hounslow':               (51.4746, -0.3680),
    'Islington':              (51.5416, -0.1022),
    'Kensington and Chelsea': (51.4991, -0.1938),
    'Kingston upon Thames':   (51.4085, -0.3064),
    'Lambeth':                (51.4571, -0.1231),
    'Lewisham':               (51.4415, -0.0117),
    'Merton':                 (51.4014, -0.1958),
    'Newham':                 (51.5077, 0.0469),
    'Redbridge':              (51.5590, 0.0741),
    'Richmond upon Thames':   (51.4479, -0.3260),
    'Southwark':              (51.4733, -0.0780),
    'Sutton':                 (51.3618, -0.1945),
    'Tower Hamlets':          (51.5099, -0.0059),
    'Waltham Forest':         (51.5908, -0.0134),
    'Wandsworth':             (51.4567, -0.1919),
    'Westminster':            (51.4973, -0.1372),
}


def _build_scatter_map(bias_df: pd.DataFrame, title: str) -> go.Figure:
    """Build a scatter_mapbox — no GeoJSON required."""
    lats, lons, names, residuals, sizes, colours = [], [], [], [], [], []

    for _, row in bias_df.iterrows():
        borough = row['borough']
        if borough not in BOROUGH_COORDS:
            continue
        lat, lon   = BOROUGH_COORDS[borough]
        residual   = row['mean_residual']
        lats.append(lat)
        lons.append(lon)
        names.append(borough)
        residuals.append(residual)
        # Marker size: proportional to abs residual, floor at 10
        sizes.append(max(abs(residual) * 4, 10))
        # Colour: green for positive (under-predict), red for negative (over-predict)
        colours.append(residual)

    fig = go.Figure(go.Scattermapbox(
        lat=lats,
        lon=lons,
        mode='markers',
        marker=go.scattermapbox.Marker(
            size=sizes,
            color=colours,
            colorscale=[
                [0.0,  '#E74C3C'],   # red   — over-predict
                [0.5,  '#F39C12'],   # amber — near zero
                [1.0,  '#2ECC71'],   # green — under-predict
            ],
            cmin=-10,
            cmax=15,
            cmid=0,
            colorbar=dict(
                title=dict(
                    text='Mean Residual<br>(+ve = underpredict)',
                    font=dict(color='#E8EDF5')
                ),
                tickfont=dict(color='#E8EDF5'),
                bgcolor='rgba(26,37,53,0.8)',
            ),
            opacity=0.85,
        ),
        text=[
            f"<b>{n}</b><br>Mean Residual: {r:+.2f}<br>{'⬆ Underpredicted' if r > 0 else '⬇ Overpredicted'}"
            for n, r in zip(names, residuals)
        ],
        hoverinfo='text',
        name='Borough Bias',
    ))

    fig.update_layout(
        title=dict(text=title, font=dict(color='#E8EDF5')),
        mapbox=dict(
            style='carto-darkmatter',
            zoom=9,
            center=dict(lat=51.509, lon=-0.118),
        ),
        height=560,
        margin=dict(l=0, r=0, t=40, b=0),
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#E8EDF5'),
    )
    return fig


def _build_bar_chart(bias_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of mean residuals sorted by value."""
    sorted_df = bias_df.sort_values('mean_residual', ascending=True)
    bar_colours = ['#2ECC71' if v >= 0 else '#E74C3C' for v in sorted_df['mean_residual']]

    fig = go.Figure(go.Bar(
        x=sorted_df['mean_residual'],
        y=sorted_df['borough'],
        orientation='h',
        marker_color=bar_colours,
        text=[f'{v:+.2f}' for v in sorted_df['mean_residual']],
        textposition='outside',
        textfont=dict(color='#E8EDF5', size=10),
    ))
    fig.update_layout(
        title='Mean Residual by Borough (+ = underpredicted, − = overpredicted)',
        xaxis_title='Mean Residual',
        yaxis_title='',
        height=700,
        yaxis=dict(tickfont=dict(size=10)),
        xaxis=dict(zeroline=True, zerolinecolor='#8899AA', zerolinewidth=1),
        **CHART_LAYOUT
    )
    return fig


def colour_residual(val):
    try:
        v = float(val)
    except (TypeError, ValueError):
        return ''
    if v > 2:
        return 'background-color: #1A3A2A; color: #2ECC71'
    elif v < -2:
        return 'background-color: #3A1A1A; color: #E74C3C'
    return ''


def render_bias_map(rf_model, df):
    st.markdown("## 🗺️ Spatial Bias Map")
    st.markdown(
        "<p style='color:#8899AA;'>Each borough is coloured by mean residual "
        "(actual − predicted). Green = underpredicted (model too low). "
        "Red = overpredicted (model too high).</p>",
        unsafe_allow_html=True
    )

    # ── Period toggle + summary metrics ──────────────────────────────────────
    ctrl_left, ctrl_right = st.columns([2, 1])

    with ctrl_left:
        period_label = st.radio(
            "Test Period",
            ["2016 (Test1)", "2023–2025 (Test2)"],
            horizontal=True,
            key="bm_period"
        )
    period = 'test1' if '2016' in period_label else 'test2'

    with ctrl_right:
        st.metric("Disparity Gap — 2016",       "11.30")
        st.metric("Disparity Gap — 2023–2025",  "18.56",
                  delta="+64% temporal drift", delta_color="inverse")

    # ── Compute bias live from the model ─────────────────────────────────────
    with st.spinner("Computing borough residuals…"):
        bias_df = compute_bias(
            rf_model,
            df,
            st.session_state['_le_borough'],
            st.session_state['_le_category'],
            period=period
        )
    if bias_df is None or bias_df.empty:
        st.warning("No data available for this period.")
        return

    # ── Map ───────────────────────────────────────────────────────────────────
    period_title = "2016 (Test1)" if period == 'test1' else "2023–2025 (Test2)"
    fig_map = _build_scatter_map(bias_df, f"Spatial Bias — Mean Residual per Borough — {period_title}")
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("---")

    # ── Borough bar chart ─────────────────────────────────────────────────────
    st.markdown("### 📊 Borough Bias Bar Chart")
    fig_bar = _build_bar_chart(bias_df)
    st.plotly_chart(fig_bar, use_container_width=True)

    # ── Borough bias table ────────────────────────────────────────────────────
    st.markdown("### 📋 Borough Bias Table")
    sorted_bias = bias_df.sort_values('mean_residual', ascending=False).reset_index(drop=True)
    styled = sorted_bias.style.map(colour_residual, subset=['mean_residual'])
    st.dataframe(styled, use_container_width=True)

    # ── Interpretation note ───────────────────────────────────────────────────
    st.info("""
**How to read this map**  
- **Green / positive residual** → model underpredicts; actual crimes exceeded forecast.  
- **Red / negative residual** → model overpredicts; forecast exceeded actual crimes.  
- **Marker size** → proportional to magnitude of bias.  
- The disparity gap grew **64%** between Test1 (2016) and Test2 (2023–2025), indicating  
  that spatial bias worsened as the model was applied further from its training window.
""")
