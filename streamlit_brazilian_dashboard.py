"""
Interactive Dashboard - Brazilian E-commerce Demand Forecasting
Comprehensive visualization of XGBoost, LSTM, and Prophet models
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from pathlib import Path
import json

# Page configuration
st.set_page_config(
    page_title="Brazilian E-commerce Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        border-radius: 10px;
        padding: 20px;
        box-shadow: 2px 2px 10px rgba(0,0,0,0.1);
    }
    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 1px 1px 5px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# Paths
DATA_DIR = Path("data/brazilian_processed")
MODEL_DIR = Path("models/brazilian")
ANALYSIS_DIR = Path("data/brazilian_analysis")

# Title
st.markdown('<h1 class="main-header">📊 Brazilian E-commerce Demand Forecasting</h1>', unsafe_allow_html=True)
st.markdown("### Comprehensive Analysis using XGBoost, LSTM, and Prophet Models")

# Sidebar
st.sidebar.title("🎯 Navigation")
page = st.sidebar.radio(
    "Select Page",
    ["📈 Overview", "🏆 Model Comparison", "📉 Predictions Analysis",
     "🔍 Feature Importance", "📊 EDA Insights", "⚙️ Model Details"]
)

st.sidebar.markdown("---")
st.sidebar.info("""
**Dataset:** Brazilian E-commerce
**Models:** XGBoost, LSTM, Prophet
**Features:** 170 engineered features
**Training:** 541 days
**Test:** 117 days
""")

# Load data
@st.cache_data
def load_data():
    """Load all necessary data"""
    data = {}

    # Model comparison
    if (MODEL_DIR / 'model_comparison.csv').exists():
        data['comparison'] = pd.read_csv(MODEL_DIR / 'model_comparison.csv')

    # Test predictions
    if (MODEL_DIR / 'test_predictions.csv').exists():
        data['predictions'] = pd.read_csv(MODEL_DIR / 'test_predictions.csv')
        data['predictions']['date'] = pd.to_datetime(data['predictions']['date'])

    # Feature importance
    if (MODEL_DIR / 'feature_importance.csv').exists():
        data['feature_importance'] = pd.read_csv(MODEL_DIR / 'feature_importance.csv')

    # Feature metadata
    if (DATA_DIR / 'comprehensive_feature_metadata.json').exists():
        with open(DATA_DIR / 'comprehensive_feature_metadata.json', 'r') as f:
            data['metadata'] = json.load(f)

    # Daily aggregated data
    if (ANALYSIS_DIR / 'daily_aggregated.csv').exists():
        data['daily'] = pd.read_csv(ANALYSIS_DIR / 'daily_aggregated.csv')
        data['daily']['date'] = pd.to_datetime(data['daily']['date'])

    # Merged transactions
    if (ANALYSIS_DIR / 'merged_transactions.csv').exists():
        data['transactions'] = pd.read_csv(ANALYSIS_DIR / 'merged_transactions.csv', nrows=10000)

    return data

data = load_data()

# ========================================================================================
# PAGE 1: OVERVIEW
# ========================================================================================
if page == "📈 Overview":
    st.header("📈 Dashboard Overview")

    col1, col2, col3, col4 = st.columns(4)

    if 'comparison' in data:
        best_model = data['comparison'].iloc[0]

        with col1:
            st.metric(
                "🏆 Best Model",
                best_model['model'],
                f"MAE: ${best_model['mae']:,.0f}"
            )

        with col2:
            st.metric(
                "📉 WMAPE",
                f"{best_model['wmape']:.2f}%",
                help="Weighted Mean Absolute Percentage Error"
            )

        with col3:
            st.metric(
                "📊 RMSE",
                f"${best_model['rmse']:,.0f}",
                help="Root Mean Squared Error"
            )

        with col4:
            if not np.isnan(best_model['mape']):
                st.metric(
                    "📈 MAPE",
                    f"{best_model['mape']:.2f}%",
                    help="Mean Absolute Percentage Error"
                )

    st.markdown("---")

    # Performance Comparison
    if 'comparison' in data:
        st.subheader("🏅 Model Performance Rankings")

        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=("MAE (Lower is Better)", "RMSE (Lower is Better)", "WMAPE (Lower is Better)")
        )

        models = data['comparison']['model']
        colors = ['#2ecc71', '#f39c12', '#e74c3c']

        # MAE
        fig.add_trace(
            go.Bar(x=models, y=data['comparison']['mae'], marker_color=colors, name='MAE'),
            row=1, col=1
        )

        # RMSE
        fig.add_trace(
            go.Bar(x=models, y=data['comparison']['rmse'], marker_color=colors, name='RMSE'),
            row=1, col=2
        )

        # WMAPE
        fig.add_trace(
            go.Bar(x=models, y=data['comparison']['wmape'], marker_color=colors, name='WMAPE'),
            row=1, col=3
        )

        fig.update_layout(height=400, showlegend=False, title_text="Model Performance Metrics")
        fig.update_yaxes(title_text="MAE ($)", row=1, col=1)
        fig.update_yaxes(title_text="RMSE ($)", row=1, col=2)
        fig.update_yaxes(title_text="WMAPE (%)", row=1, col=3)

        st.plotly_chart(fig, use_container_width=True)

    # Dataset Statistics
    st.markdown("---")
    st.subheader("📊 Dataset Statistics")

    if 'daily' in data:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Days", f"{len(data['daily']):,}")
            st.metric("Total Revenue", f"${data['daily']['daily_revenue'].sum():,.0f}")

        with col2:
            st.metric("Total Orders", f"{int(data['daily']['daily_orders'].sum()):,}")
            st.metric("Avg Daily Revenue", f"${data['daily']['daily_revenue'].mean():,.0f}")

        with col3:
            st.metric("Unique Customers", f"{int(data['daily']['daily_unique_customers'].sum()):,}")
            st.metric("Avg Review Score", f"{data['daily']['avg_daily_review_score'].mean():.2f}⭐")

# ========================================================================================
# PAGE 2: MODEL COMPARISON
# ========================================================================================
elif page == "🏆 Model Comparison":
    st.header("🏆 Model Comparison")

    if 'comparison' in data:
        # Metrics Table
        st.subheader("📋 Detailed Metrics")

        comparison_styled = data['comparison'].copy()
        comparison_styled['mae'] = comparison_styled['mae'].apply(lambda x: f"${x:,.2f}")
        comparison_styled['rmse'] = comparison_styled['rmse'].apply(lambda x: f"${x:,.2f}")
        comparison_styled['mape'] = comparison_styled['mape'].apply(lambda x: f"{x:.2f}%" if not np.isnan(x) else "N/A")
        comparison_styled['wmape'] = comparison_styled['wmape'].apply(lambda x: f"{x:.2f}%")

        st.dataframe(comparison_styled, use_container_width=True)

        # Radar Chart
        st.subheader("🎯 Performance Radar Chart")

        # Normalize metrics (inverse for MAE, RMSE, WMAPE - lower is better)
        normalized_data = data['comparison'].copy()
        for metric in ['mae', 'rmse', 'wmape']:
            max_val = normalized_data[metric].max()
            normalized_data[f'{metric}_normalized'] = (max_val - normalized_data[metric]) / max_val * 100

        fig = go.Figure()

        for i, row in normalized_data.iterrows():
            fig.add_trace(go.Scatterpolar(
                r=[row['mae_normalized'], row['rmse_normalized'], row['wmape_normalized']],
                theta=['MAE', 'RMSE', 'WMAPE'],
                fill='toself',
                name=row['model']
            ))

        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            showlegend=True,
            title="Model Performance (Normalized - Higher is Better)",
            height=500
        )

        st.plotly_chart(fig, use_container_width=True)

# ========================================================================================
# PAGE 3: PREDICTIONS ANALYSIS
# ========================================================================================
elif page == "📉 Predictions Analysis":
    st.header("📉 Predictions vs Actual")

    if 'predictions' in data:
        # Time series plot
        st.subheader("📈 Forecast Comparison")

        fig = go.Figure()

        # Actual
        fig.add_trace(go.Scatter(
            x=data['predictions']['date'],
            y=data['predictions']['actual'],
            mode='lines+markers',
            name='Actual',
            line=dict(color='black', width=2),
            marker=dict(size=6)
        ))

        # XGBoost
        if 'xgboost' in data['predictions'].columns:
            fig.add_trace(go.Scatter(
                x=data['predictions']['date'],
                y=data['predictions']['xgboost'],
                mode='lines',
                name='XGBoost',
                line=dict(color='#2ecc71', width=2)
            ))

        # LSTM
        if 'lstm' in data['predictions'].columns:
            fig.add_trace(go.Scatter(
                x=data['predictions']['date'],
                y=data['predictions']['lstm'],
                mode='lines',
                name='LSTM',
                line=dict(color='#f39c12', width=2)
            ))

        # Prophet
        if 'prophet' in data['predictions'].columns:
            fig.add_trace(go.Scatter(
                x=data['predictions']['date'],
                y=data['predictions']['prophet'],
                mode='lines',
                name='Prophet',
                line=dict(color='#e74c3c', width=2)
            ))

        fig.update_layout(
            title="Daily Revenue Forecasts - Test Period",
            xaxis_title="Date",
            yaxis_title="Daily Revenue ($)",
            hovermode='x unified',
            height=600
        )

        st.plotly_chart(fig, use_container_width=True)

        # Residual Analysis
        st.markdown("---")
        st.subheader("🔍 Residual Analysis")

        model_select = st.selectbox(
            "Select Model",
            ['xgboost', 'lstm', 'prophet'],
            format_func=lambda x: x.upper()
        )

        if model_select in data['predictions'].columns:
            residuals = data['predictions']['actual'] - data['predictions'][model_select]

            col1, col2 = st.columns(2)

            with col1:
                # Residuals over time
                fig_resid = go.Figure()
                fig_resid.add_trace(go.Scatter(
                    x=data['predictions']['date'],
                    y=residuals,
                    mode='markers',
                    name='Residuals',
                    marker=dict(color=residuals, colorscale='RdYlGn', showscale=True)
                ))
                fig_resid.add_hline(y=0, line_dash="dash", line_color="black")
                fig_resid.update_layout(
                    title=f"{model_select.upper()} - Residuals Over Time",
                    xaxis_title="Date",
                    yaxis_title="Residual ($)",
                    height=400
                )
                st.plotly_chart(fig_resid, use_container_width=True)

            with col2:
                # Residual distribution
                fig_hist = go.Figure()
                fig_hist.add_trace(go.Histogram(
                    x=residuals,
                    nbinsx=30,
                    marker_color='#3498db',
                    name='Residuals'
                ))
                fig_hist.update_layout(
                    title=f"{model_select.upper()} - Residual Distribution",
                    xaxis_title="Residual ($)",
                    yaxis_title="Frequency",
                    height=400
                )
                st.plotly_chart(fig_hist, use_container_width=True)

            # Statistics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Mean Residual", f"${residuals.mean():,.2f}")
            with col2:
                st.metric("Std Deviation", f"${residuals.std():,.2f}")
            with col3:
                st.metric("Min Residual", f"${residuals.min():,.2f}")
            with col4:
                st.metric("Max Residual", f"${residuals.max():,.2f}")

# ========================================================================================
# PAGE 4: FEATURE IMPORTANCE
# ========================================================================================
elif page == "🔍 Feature Importance":
    st.header("🔍 Feature Importance Analysis")

    if 'feature_importance' in data:
        st.subheader("📊 Top Features from XGBoost Model")

        # Top N selector
        top_n = st.slider("Number of features to display", 10, 50, 20)

        top_features = data['feature_importance'].head(top_n)

        # Horizontal bar chart
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=top_features['importance'],
            y=top_features['feature'],
            orientation='h',
            marker=dict(
                color=top_features['importance'],
                colorscale='Viridis',
                showscale=True
            )
        ))

        fig.update_layout(
            title=f"Top {top_n} Most Important Features",
            xaxis_title="Importance Score",
            yaxis_title="Feature",
            height=max(400, top_n * 20),
            yaxis={'categoryorder': 'total ascending'}
        )

        st.plotly_chart(fig, use_container_width=True)

        # Feature categories
        if 'metadata' in data:
            st.markdown("---")
            st.subheader("📁 Feature Categories")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric("Temporal Features", len(data['metadata']['temporal_features']))
                st.metric("Lag Features", len(data['metadata']['lag_features']))

            with col2:
                st.metric("Rolling Features", len(data['metadata']['rolling_features']))
                st.metric("EMA Features", len(data['metadata']['ema_features']))

            with col3:
                st.metric("Difference Features", len(data['metadata']['diff_features']))
                st.metric("Statistical Features", len(data['metadata']['stat_features']))

# ========================================================================================
# PAGE 5: EDA INSIGHTS
# ========================================================================================
elif page == "📊 EDA Insights":
    st.header("📊 Exploratory Data Analysis Insights")

    if 'daily' in data:
        # Revenue over time
        st.subheader("📈 Revenue Trend")

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=data['daily']['date'],
            y=data['daily']['daily_revenue'],
            mode='lines',
            name='Daily Revenue',
            fill='tozeroy',
            line=dict(color='#3498db')
        ))

        fig.update_layout(
            title="Daily Revenue Over Time",
            xaxis_title="Date",
            yaxis_title="Revenue ($)",
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

        # Orders vs Revenue
        st.markdown("---")
        st.subheader("📊 Orders vs Revenue Correlation")

        col1, col2 = st.columns(2)

        with col1:
            fig = px.scatter(
                data['daily'],
                x='daily_orders',
                y='daily_revenue',
                trendline='ols',
                title='Orders vs Revenue',
                labels={'daily_orders': 'Daily Orders', 'daily_revenue': 'Daily Revenue ($)'},
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Average basket size
            data['daily']['avg_basket'] = data['daily']['daily_revenue'] / data['daily']['daily_orders']

            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=data['daily']['avg_basket'],
                nbinsx=50,
                marker_color='#2ecc71'
            ))
            fig.update_layout(
                title='Average Basket Size Distribution',
                xaxis_title='Basket Size ($)',
                yaxis_title='Frequency',
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

# ========================================================================================
# PAGE 6: MODEL DETAILS
# ========================================================================================
elif page == "⚙️ Model Details":
    st.header("⚙️ Model Configuration Details")

    tab1, tab2, tab3 = st.tabs(["🌲 XGBoost", "🧠 LSTM", "📈 Prophet"])

    with tab1:
        st.subheader("XGBoost Configuration")
        st.markdown("""
        **Model Type:** Gradient Boosting Decision Trees
        **Best Hyperparameters (from Grid Search):**
        - max_depth: 5
        - learning_rate: 0.05
        - n_estimators: 200
        - subsample: 0.8
        - colsample_bytree: 0.8

        **Training:**
        - Features: 140 engineered features
        - Training samples: 541 days
        - Validation samples: 116 days
        - Early stopping: 20 rounds

        **Performance:**
        - Best validation MAE: $1,763.31
        - Test MAE: $1,267.93
        - Test WMAPE: 7.59%
        """)

    with tab2:
        st.subheader("LSTM Configuration")
        st.markdown("""
        **Model Type:** Long Short-Term Memory Neural Network
        **Architecture:**
        - Layer 1: LSTM(128 units, return_sequences=True)
        - Dropout: 0.2
        - Layer 2: LSTM(64 units)
        - Dropout: 0.2
        - Dense: 32 units (ReLU activation)
        - Output: 1 unit

        **Training:**
        - Sequence length: 30 days
        - Features: Top 20 from XGBoost importance
        - Optimizer: Adam (lr=0.001)
        - Early stopping patience: 15 epochs
        - Epochs trained: 33

        **Performance:**
        - Test MAE: $13,098.53
        - Test WMAPE: 96.46%
        """)

    with tab3:
        st.subheader("Prophet Configuration")
        st.markdown("""
        **Model Type:** Facebook Prophet Time Series Model
        **Configuration:**
        - Seasonality mode: Multiplicative
        - Yearly seasonality: Enabled
        - Weekly seasonality: Enabled
        - Daily seasonality: Disabled
        - Custom monthly seasonality: Added (Fourier order=5)

        **Training:**
        - Training data: 657 days (train + validation)
        - Changepoint prior scale: 0.05
        - Seasonality prior scale: 10.0

        **Performance:**
        - Test MAE: $20,206.73
        - Test WMAPE: 121.00%
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #7f8c8d;'>
    <p>Brazilian E-commerce Demand Forecasting Dashboard | Data: 2016-2018 | Models: XGBoost, LSTM, Prophet</p>
</div>
""", unsafe_allow_html=True)
