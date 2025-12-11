"""
Streamlit MVP Dashboard for Demand Forecasting with API Integration
Comprehensive dashboard for XGBoost + Prophet ensemble forecasting
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import requests
import os
import time

# Page configuration
st.set_page_config(
    page_title="Demand Forecasting MVP",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1f77b4, #2ca02c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }

    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }

    .stAlert {
        border-radius: 0.5rem;
    }
    </style>
""", unsafe_allow_html=True)


# API Helper Functions
def check_api_health():
    """Check if API is healthy"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        if response.status_code == 200:
            return True, response.json()
        return False, None
    except:
        return False, None


def extract_data(days_back=90):
    """Extract data from Shopify via API"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/data/extract",
            json={"days_back": days_back},
            timeout=120
        )
        if response.status_code == 200:
            return True, response.json()
        return False, response.json()
    except Exception as e:
        return False, {"detail": str(e)}


def train_models(days_back=90, forecast_horizon=30):
    """Train models via API"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/train",
            json={"days_back": days_back, "forecast_horizon": forecast_horizon},
            timeout=600
        )
        if response.status_code == 200:
            return True, response.json()
        return False, response.json()
    except Exception as e:
        return False, {"detail": str(e)}


def get_training_status():
    """Get training status"""
    try:
        response = requests.get(f"{API_BASE_URL}/train/status", timeout=5)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def generate_forecast(sku=None, location=None, forecast_days=30):
    """Generate forecast via API"""
    try:
        payload = {"forecast_days": forecast_days}
        if sku:
            payload["sku"] = sku
        if location:
            payload["location"] = location

        response = requests.post(
            f"{API_BASE_URL}/forecast",
            json=payload,
            timeout=120
        )
        if response.status_code == 200:
            return pd.DataFrame(response.json())
        return None
    except:
        return None


def get_forecast_summary():
    """Get forecast summary"""
    try:
        response = requests.get(f"{API_BASE_URL}/forecasts/summary", timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def get_metrics():
    """Get model metrics"""
    try:
        response = requests.get(f"{API_BASE_URL}/metrics", timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


def get_inventory():
    """Get current inventory"""
    try:
        response = requests.get(f"{API_BASE_URL}/inventory/current", timeout=10)
        if response.status_code == 200:
            return response.json()
        return None
    except:
        return None


# Data loading functions (fallback to CSV if API not available)
@st.cache_data
def load_forecasts():
    """Load demand forecasts"""
    try:
        df = pd.read_csv('data/processed/demand_forecasts_30days.csv')
        df['date'] = pd.to_datetime(df['date'])
        return df
    except:
        return None


@st.cache_data
def load_procurement():
    """Load procurement recommendations"""
    try:
        df = pd.read_csv('data/processed/procurement_recommendations.csv')
        return df
    except:
        return None


# Main Application
def main():
    # Header
    st.markdown('<div class="main-header">🚀 Demand Forecasting MVP Dashboard</div>', unsafe_allow_html=True)
    st.markdown("**XGBoost + Prophet Ensemble with GraphQL Data Integration**")
    st.markdown("---")

    # Check API health
    api_healthy, health_data = check_api_health()

    if api_healthy:
        st.sidebar.success("✅ API Connected")
        if health_data:
            st.sidebar.metric("Models Loaded", health_data.get('total_models', 0))
    else:
        st.sidebar.error("⚠️ API Offline - Using cached data")

    # Sidebar Navigation
    st.sidebar.title("🎛️ Control Panel")

    page = st.sidebar.radio(
        "Navigation",
        [
            "🏠 Home",
            "📊 Data Management",
            "🤖 Model Training",
            "🔮 Forecasting",
            "📈 Analytics",
            "⚙️ Settings"
        ]
    )

    # Page Routing
    if page == "🏠 Home":
        show_home(api_healthy, health_data)
    elif page == "📊 Data Management":
        show_data_management()
    elif page == "🤖 Model Training":
        show_model_training()
    elif page == "🔮 Forecasting":
        show_forecasting()
    elif page == "📈 Analytics":
        show_analytics()
    elif page == "⚙️ Settings":
        show_settings()


def show_home(api_healthy, health_data):
    """Home page with overview"""
    st.header("🏠 Welcome to Demand Forecasting MVP")

    # Quick stats
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("API Status", "Online" if api_healthy else "Offline")

    with col2:
        if health_data:
            st.metric("Models Loaded", health_data.get('total_models', 0))
        else:
            st.metric("Models Loaded", "N/A")

    with col3:
        forecasts = load_forecasts()
        if forecasts is not None:
            st.metric("SKUs Forecasted", forecasts['sku'].nunique())
        else:
            st.metric("SKUs Forecasted", "N/A")

    with col4:
        if forecasts is not None:
            st.metric("Total Demand (30d)", f"{forecasts['predicted_quantity'].sum():,.0f}")
        else:
            st.metric("Total Demand", "N/A")

    st.markdown("---")

    # Features
    st.subheader("✨ Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.info("""
        **📡 GraphQL Data Ingestion**
        - Real-time Shopify data extraction
        - Inventory levels & orders
        - Product variants
        - Multi-location support
        """)

    with col2:
        st.success("""
        **🤖 Ensemble Forecasting**
        - XGBoost gradient boosting
        - Prophet time series
        - 50+ engineered features
        - SKU-level predictions
        """)

    with col3:
        st.warning("""
        **🔌 REST API**
        - FastAPI backend
        - Real-time forecasts
        - Model training
        - Performance metrics
        """)

    st.markdown("---")

    # Quick Start Guide
    st.subheader("🚀 Quick Start Guide")

    with st.expander("1️⃣ Extract Data from Shopify", expanded=False):
        st.markdown("""
        Navigate to **📊 Data Management** and click "Extract Data from Shopify".
        This will fetch:
        - Historical orders (last 90 days)
        - Current inventory levels
        - Product catalog
        - Location data
        """)

    with st.expander("2️⃣ Train Ensemble Models", expanded=False):
        st.markdown("""
        Go to **🤖 Model Training** and click "Start Training".
        The system will:
        - Engineer 50+ features
        - Train XGBoost models
        - Train Prophet models
        - Evaluate performance
        """)

    with st.expander("3️⃣ Generate Forecasts", expanded=False):
        st.markdown("""
        Visit **🔮 Forecasting** to:
        - Generate 30-day forecasts
        - View predictions by SKU
        - Export recommendations
        - Analyze demand patterns
        """)

    # Recent Activity
    if forecasts is not None:
        st.markdown("---")
        st.subheader("📊 Latest Forecast Overview")

        fig = px.line(
            forecasts.groupby('date')['predicted_quantity'].sum().reset_index(),
            x='date',
            y='predicted_quantity',
            title='30-Day Demand Forecast'
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)


def show_data_management():
    """Data extraction and management page"""
    st.header("📊 Data Management")

    tab1, tab2, tab3 = st.tabs(["Extract Data", "View Data", "Data Status"])

    with tab1:
        st.subheader("Extract Data from Shopify GraphQL API")

        col1, col2 = st.columns([2, 1])

        with col1:
            days_back = st.slider("Days of historical data", 30, 365, 90)
            include_inventory = st.checkbox("Include inventory levels", value=True)
            include_products = st.checkbox("Include product catalog", value=True)
            include_orders = st.checkbox("Include order history", value=True)

        with col2:
            st.info(f"""
            **Extraction Settings:**
            - Historical period: {days_back} days
            - Inventory: {'Yes' if include_inventory else 'No'}
            - Products: {'Yes' if include_products else 'No'}
            - Orders: {'Yes' if include_orders else 'No'}
            """)

        if st.button("🚀 Extract Data from Shopify", type="primary"):
            with st.spinner("Extracting data from Shopify..."):
                success, result = extract_data(days_back)

                if success:
                    st.success("✅ Data extracted successfully!")
                    st.json(result)
                else:
                    st.error(f"❌ Extraction failed: {result.get('detail', 'Unknown error')}")

    with tab2:
        st.subheader("View Extracted Data")

        data_type = st.selectbox("Select data type", ["Orders", "Line Items", "Inventory", "Locations"])

        file_map = {
            "Orders": "data/processed/orders.csv",
            "Line Items": "data/processed/line_items.csv",
            "Inventory": "data/processed/inventory.csv",
            "Locations": "data/processed/locations.csv"
        }

        file_path = file_map.get(data_type)

        if os.path.exists(file_path):
            df = pd.read_csv(file_path)
            st.dataframe(df.head(100), use_container_width=True)
            st.info(f"Showing first 100 of {len(df)} records")

            # Download button
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                f"📥 Download {data_type} CSV",
                data=csv,
                file_name=f"{data_type.lower()}_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
        else:
            st.warning(f"No {data_type} data found. Please extract data first.")

    with tab3:
        st.subheader("Data Status")

        files = {
            "Orders": "data/processed/orders.csv",
            "Line Items": "data/processed/line_items.csv",
            "Inventory": "data/processed/inventory.csv",
            "Locations": "data/processed/locations.csv",
            "Historical Demand": "data/processed/historical_demand.csv"
        }

        for name, path in files.items():
            if os.path.exists(path):
                size = os.path.getsize(path) / 1024
                mod_time = datetime.fromtimestamp(os.path.getmtime(path))
                df = pd.read_csv(path)
                st.success(f"✅ **{name}**: {len(df)} records, {size:.1f} KB (Updated: {mod_time.strftime('%Y-%m-%d %H:%M')})")
            else:
                st.error(f"❌ **{name}**: Not found")


def show_model_training():
    """Model training page"""
    st.header("🤖 Model Training")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.subheader("Train Ensemble Models")

        days_back = st.slider("Historical data period (days)", 30, 365, 90)
        forecast_horizon = st.slider("Forecast horizon (days)", 7, 90, 30)

        st.info("""
        **Ensemble Configuration:**
        - **XGBoost**: 60% weight, gradient boosting
        - **Prophet**: 40% weight, time series decomposition
        - **Features**: Lag, rolling, temporal (50+ features)
        """)

        if st.button("🚀 Start Training", type="primary"):
            with st.spinner("Training ensemble models..."):
                progress_bar = st.progress(0)
                status_text = st.empty()

                success, result = train_models(days_back, forecast_horizon)

                if success:
                    st.success("✅ Training completed successfully!")
                    st.json(result)
                    progress_bar.progress(100)
                else:
                    st.error(f"❌ Training failed: {result.get('detail', 'Unknown error')}")

    with col2:
        st.subheader("Training Status")

        status = get_training_status()

        if status:
            if status["is_training"]:
                st.warning(f"⏳ Training in progress: {status['progress']}%")
                st.progress(status['progress'] / 100)
                st.caption(status['message'])
            else:
                st.info(status['message'])

        # Auto-refresh during training
        if status and status["is_training"]:
            time.sleep(2)
            st.rerun()


def show_forecasting():
    """Forecasting page"""
    st.header("🔮 Generate Forecasts")

    # Load available SKUs and locations
    forecasts = load_forecasts()

    if forecasts is not None:
        skus = sorted(forecasts['sku'].unique())
        locations = sorted(forecasts['location'].unique())
    else:
        skus = []
        locations = []

    col1, col2, col3 = st.columns(3)

    with col1:
        selected_sku = st.selectbox("Select SKU (optional)", ["All"] + skus)

    with col2:
        selected_location = st.selectbox("Select Location (optional)", ["All"] + locations)

    with col3:
        forecast_days = st.number_input("Forecast Days", 7, 90, 30)

    if st.button("🔮 Generate Forecast", type="primary"):
        with st.spinner("Generating forecasts..."):
            sku = None if selected_sku == "All" else selected_sku
            location = None if selected_location == "All" else selected_location

            forecast_df = generate_forecast(sku, location, forecast_days)

            if forecast_df is not None and len(forecast_df) > 0:
                st.success(f"✅ Generated {len(forecast_df)} forecast records")

                # Visualizations
                st.subheader("📈 Forecast Visualization")

                # Time series plot
                fig = px.line(
                    forecast_df,
                    x='date',
                    y='predicted_quantity',
                    color='sku',
                    title=f'Demand Forecast ({forecast_days} days)'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

                # Summary table
                st.subheader("📋 Forecast Summary")
                summary = forecast_df.groupby('sku')['predicted_quantity'].agg(['sum', 'mean', 'max']).round(2)
                summary.columns = ['Total', 'Avg Daily', 'Peak']
                st.dataframe(summary, use_container_width=True)

                # Download
                csv = forecast_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 Download Forecast",
                    data=csv,
                    file_name=f"forecast_{datetime.now().strftime('%Y%m%d')}.csv",
                    mime="text/csv"
                )
            else:
                st.error("❌ Failed to generate forecast")

    # Show cached forecasts
    if forecasts is not None:
        st.markdown("---")
        st.subheader("📊 Cached Forecasts")

        st.dataframe(forecasts.head(50), use_container_width=True)


def show_analytics():
    """Analytics and metrics page"""
    st.header("📈 Analytics & Performance")

    metrics_data = get_metrics()

    if metrics_data:
        # Overall metrics
        st.subheader("🎯 Overall Model Performance")

        col1, col2, col3 = st.columns(3)

        overall = metrics_data.get('overall', {})

        with col1:
            st.metric("Average MAE", f"{overall.get('avg_mae', 0):.2f}")

        with col2:
            st.metric("Average RMSE", f"{overall.get('avg_rmse', 0):.2f}")

        with col3:
            st.metric("Average MAPE", f"{overall.get('avg_mape', 0):.1f}%")

        st.markdown("---")

        # Best and worst models
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("🏆 Best Performing Models")
            best_models = pd.DataFrame(metrics_data.get('best_models', []))
            if not best_models.empty:
                st.dataframe(best_models, hide_index=True, use_container_width=True)

        with col2:
            st.subheader("⚠️ Models Needing Improvement")
            worst_models = pd.DataFrame(metrics_data.get('worst_models', []))
            if not worst_models.empty:
                st.dataframe(worst_models, hide_index=True, use_container_width=True)

    else:
        st.warning("No metrics available. Please train models first.")

    # Inventory analytics
    st.markdown("---")
    st.subheader("📦 Current Inventory Status")

    inventory_data = get_inventory()

    if inventory_data:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Available", f"{inventory_data.get('total_available', 0):,}")

        with col2:
            st.metric("Total Committed", f"{inventory_data.get('total_committed', 0):,}")

        with col3:
            st.metric("Total Incoming", f"{inventory_data.get('total_incoming', 0):,}")

        # Low stock items
        low_stock = inventory_data.get('low_stock', [])
        if low_stock:
            st.warning(f"⚠️ {len(low_stock)} items with low stock")
            st.dataframe(pd.DataFrame(low_stock), hide_index=True)
    else:
        st.info("No inventory data available")


def show_settings():
    """Settings page"""
    st.header("⚙️ Settings & Configuration")

    # API Settings
    st.subheader("🔌 API Configuration")

    api_url = st.text_input("API Base URL", value=API_BASE_URL)
    st.info(f"Current API: {API_BASE_URL}")

    if st.button("Test API Connection"):
        healthy, data = check_api_health()
        if healthy:
            st.success("✅ API is healthy!")
            st.json(data)
        else:
            st.error("❌ Cannot connect to API")

    # Model Settings
    st.markdown("---")
    st.subheader("🤖 Model Configuration")

    st.code("""
    Ensemble Weights:
    - XGBoost: 60%
    - Prophet: 40%

    XGBoost Parameters:
    - n_estimators: 100
    - max_depth: 5
    - learning_rate: 0.1

    Prophet Parameters:
    - seasonality_mode: multiplicative
    - weekly_seasonality: True
    """)

    # Cache Management
    st.markdown("---")
    st.subheader("🗄️ Cache Management")

    if st.button("Clear Cache"):
        st.cache_data.clear()
        st.success("Cache cleared!")
        st.rerun()

    # Documentation
    st.markdown("---")
    st.subheader("📖 Documentation")

    st.markdown("""
    ### API Endpoints

    - `GET /health` - Check API health
    - `POST /data/extract` - Extract Shopify data
    - `POST /train` - Train models
    - `POST /forecast` - Generate forecasts
    - `GET /metrics` - Get model metrics
    - `GET /inventory/current` - Get current inventory

    ### Quick Commands

    ```bash
    # Start API server
    python api_server.py

    # Or with uvicorn
    uvicorn api_server:app --reload

    # Start Streamlit dashboard
    streamlit run streamlit_app_mvp.py
    ```
    """)


if __name__ == "__main__":
    main()
