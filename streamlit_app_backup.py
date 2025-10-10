"""
Streamlit Dashboard for Demand Forecasting Results
Interactive visualization of SKU-level demand forecasts and procurement recommendations
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import os

# Page configuration
st.set_page_config(
    page_title="Demand Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

# Data loading functions
@st.cache_data
def load_forecasts():
    """Load demand forecasts"""
    try:
        df = pd.read_csv('data/processed/demand_forecasts_30days.csv')
        df['date'] = pd.to_datetime(df['date'])
        return df
    except FileNotFoundError:
        st.error("Forecast data not found. Please run 'python train_demand_forecast.py' first.")
        return None

@st.cache_data
def load_procurement():
    """Load procurement recommendations"""
    try:
        df = pd.read_csv('data/processed/procurement_recommendations.csv')
        return df
    except FileNotFoundError:
        st.error("Procurement data not found. Please run 'python generate_procurement_report.py' first.")
        return None

@st.cache_data
def load_metrics():
    """Load model performance metrics"""
    try:
        df = pd.read_csv('data/processed/model_metrics.csv')
        return df
    except FileNotFoundError:
        return None

@st.cache_data
def load_feature_importance():
    """Load feature importance"""
    try:
        df = pd.read_csv('data/processed/feature_importance.csv')
        return df
    except FileNotFoundError:
        return None

# Main app
def main():
    # Header
    st.markdown('<div class="main-header">📊 Demand Forecasting Dashboard</div>', unsafe_allow_html=True)
    st.markdown("---")

    # Load data
    forecasts_df = load_forecasts()
    procurement_df = load_procurement()
    metrics_df = load_metrics()
    feature_importance_df = load_feature_importance()

    if forecasts_df is None or procurement_df is None:
        st.stop()

    # Sidebar
    st.sidebar.title("🔍 Filters & Navigation")

    # Page selection
    page = st.sidebar.radio(
        "Select Page",
        ["📈 Overview", "🎯 Forecasts", "🛒 Procurement", "📊 Model Performance", "⚙️ Settings"]
    )

    # Location filter
    locations = ['All'] + sorted(forecasts_df['location'].unique().tolist())
    selected_location = st.sidebar.selectbox("Select Location", locations)

    # SKU filter
    if selected_location != 'All':
        available_skus = forecasts_df[forecasts_df['location'] == selected_location]['sku'].unique()
    else:
        available_skus = forecasts_df['sku'].unique()

    # Date range filter
    min_date = forecasts_df['date'].min()
    max_date = forecasts_df['date'].max()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📅 Forecast Period")
    st.sidebar.info(f"{min_date.strftime('%Y-%m-%d')} to {max_date.strftime('%Y-%m-%d')}")

    # Page routing
    if page == "📈 Overview":
        show_overview(forecasts_df, procurement_df, metrics_df)
    elif page == "🎯 Forecasts":
        show_forecasts(forecasts_df, selected_location, available_skus)
    elif page == "🛒 Procurement":
        show_procurement(procurement_df, selected_location)
    elif page == "📊 Model Performance":
        show_model_performance(metrics_df, feature_importance_df)
    elif page == "⚙️ Settings":
        show_settings()

def show_overview(forecasts_df, procurement_df, metrics_df):
    """Overview page with key metrics and summaries"""

    st.header("📊 Executive Summary")

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        total_demand = forecasts_df['predicted_quantity'].sum()
        st.metric(
            "Total Forecasted Demand",
            f"{total_demand:,.0f} units",
            help="Total demand across all SKUs for next 30 days"
        )

    with col2:
        total_order = procurement_df['Recommended_Order_Qty'].sum()
        st.metric(
            "Recommended Order Qty",
            f"{total_order:,.0f} units",
            delta=f"+{((total_order/total_demand - 1) * 100):.1f}%",
            help="Includes safety stock and lead time buffer"
        )

    with col3:
        num_skus = forecasts_df['sku'].nunique()
        st.metric(
            "SKUs Forecasted",
            f"{num_skus}",
            help="Number of unique SKUs with forecasts"
        )

    with col4:
        avg_daily = forecasts_df.groupby('date')['predicted_quantity'].sum().mean()
        st.metric(
            "Avg Daily Demand",
            f"{avg_daily:,.0f} units",
            help="Average daily demand across all SKUs"
        )

    st.markdown("---")

    # Two columns for charts
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📈 Demand Trend (Next 30 Days)")

        # Daily demand trend
        daily_demand = forecasts_df.groupby('date')['predicted_quantity'].sum().reset_index()

        fig = px.line(
            daily_demand,
            x='date',
            y='predicted_quantity',
            title='Total Daily Demand Forecast',
            labels={'predicted_quantity': 'Demand (units)', 'date': 'Date'}
        )
        fig.update_traces(line_color='#1f77b4', line_width=3)
        fig.update_layout(height=400, hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("📍 Demand by Location")

        # Location breakdown
        location_demand = forecasts_df.groupby('location')['predicted_quantity'].sum().reset_index()
        location_demand = location_demand.sort_values('predicted_quantity', ascending=False)

        fig = px.bar(
            location_demand,
            x='location',
            y='predicted_quantity',
            title='30-Day Demand by Fulfillment Location',
            labels={'predicted_quantity': 'Total Demand (units)', 'location': 'Location'},
            color='predicted_quantity',
            color_continuous_scale='Blues'
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Top SKUs section
    st.markdown("---")
    st.subheader("🏆 Top 10 SKUs by Forecasted Demand")

    top_skus = forecasts_df.groupby('sku')['predicted_quantity'].sum().sort_values(ascending=False).head(10).reset_index()

    fig = px.bar(
        top_skus,
        x='predicted_quantity',
        y='sku',
        orientation='h',
        title='Top 10 SKUs',
        labels={'predicted_quantity': 'Total Demand (units)', 'sku': 'SKU'},
        color='predicted_quantity',
        color_continuous_scale='Viridis'
    )
    fig.update_layout(height=400, showlegend=False, yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)

    # Demand categories
    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📊 Demand Distribution")

        category_counts = procurement_df['Demand_Category'].value_counts()

        fig = px.pie(
            values=category_counts.values,
            names=category_counts.index,
            title='SKU Distribution by Demand Category',
            color_discrete_sequence=['#ff7f0e', '#2ca02c', '#d62728']
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("⚠️ Critical SKUs")

        if metrics_df is not None:
            # Critical SKUs: high demand + high variability
            critical = procurement_df[
                (procurement_df['Total_30day_Demand'] > procurement_df['Total_30day_Demand'].quantile(0.75)) &
                (procurement_df['Std_Demand'] > procurement_df['Std_Demand'].quantile(0.75))
            ]

            st.metric("Critical SKUs Identified", len(critical))
            st.info("High demand + High variability = Requires close monitoring")

            if len(critical) > 0:
                st.dataframe(
                    critical[['sku', 'location', 'Total_30day_Demand', 'Recommended_Order_Qty']].head(5),
                    hide_index=True
                )

    # Model performance summary
    if metrics_df is not None:
        st.markdown("---")
        st.subheader("🎯 Model Performance Summary")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Average MAE", f"{metrics_df['mae'].mean():.2f}", help="Mean Absolute Error")
        with col2:
            st.metric("Average RMSE", f"{metrics_df['rmse'].mean():.2f}", help="Root Mean Squared Error")
        with col3:
            st.metric("Average MAPE", f"{metrics_df['mape'].mean():.1f}%", help="Mean Absolute Percentage Error")

def show_forecasts(forecasts_df, selected_location, available_skus):
    """Detailed forecasts page"""

    st.header("🎯 Demand Forecasts")

    # Filter data
    if selected_location != 'All':
        filtered_df = forecasts_df[forecasts_df['location'] == selected_location]
    else:
        filtered_df = forecasts_df

    # SKU selection
    selected_skus = st.multiselect(
        "Select SKUs to visualize",
        options=sorted(available_skus),
        default=sorted(available_skus)[:5],
        help="Select one or more SKUs to view forecasts"
    )

    if not selected_skus:
        st.warning("Please select at least one SKU to visualize.")
        return

    # Filter by selected SKUs
    chart_df = filtered_df[filtered_df['sku'].isin(selected_skus)]

    # Time series chart
    st.subheader("📈 Forecast Time Series")

    fig = px.line(
        chart_df,
        x='date',
        y='predicted_quantity',
        color='sku',
        title=f'Demand Forecast by SKU ({selected_location})',
        labels={'predicted_quantity': 'Predicted Demand (units)', 'date': 'Date', 'sku': 'SKU'}
    )
    fig.update_layout(height=500, hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)

    # Weekly aggregation
    st.subheader("📅 Weekly Demand Forecast")

    chart_df['week'] = chart_df['date'].dt.isocalendar().week
    weekly_df = chart_df.groupby(['week', 'sku'])['predicted_quantity'].sum().reset_index()

    fig = px.bar(
        weekly_df,
        x='week',
        y='predicted_quantity',
        color='sku',
        title='Weekly Demand by SKU',
        labels={'predicted_quantity': 'Weekly Demand (units)', 'week': 'Week Number'},
        barmode='group'
    )
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    # Detailed data table
    st.subheader("📋 Detailed Forecast Data")

    # Summary statistics
    summary = chart_df.groupby('sku')['predicted_quantity'].agg(['sum', 'mean', 'max', 'std']).round(2)
    summary.columns = ['Total 30-day', 'Avg Daily', 'Peak Daily', 'Std Dev']
    summary = summary.sort_values('Total 30-day', ascending=False)

    st.dataframe(summary, use_container_width=True)

    # Download button
    csv = chart_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Download Forecast Data (CSV)",
        data=csv,
        file_name=f"forecast_{selected_location}_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv"
    )

def show_procurement(procurement_df, selected_location):
    """Procurement recommendations page"""

    st.header("🛒 Procurement Recommendations")

    # Filter by location
    if selected_location != 'All':
        filtered_df = procurement_df[procurement_df['location'] == selected_location]
    else:
        filtered_df = procurement_df

    # Summary metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total SKUs",
            len(filtered_df),
            help="Number of SKUs requiring procurement"
        )

    with col2:
        total_demand = filtered_df['Total_30day_Demand'].sum()
        st.metric(
            "Total Demand (30d)",
            f"{total_demand:,.0f} units",
            help="Total forecasted demand"
        )

    with col3:
        total_order = filtered_df['Recommended_Order_Qty'].sum()
        st.metric(
            "Total Order Qty",
            f"{total_order:,.0f} units",
            help="Total recommended order quantity"
        )

    st.markdown("---")

    # Priority tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🔥 High Priority", "📊 All SKUs", "⚠️ Critical Items", "📈 Analytics"])

    with tab1:
        st.subheader("Top 20 High Priority SKUs")

        high_priority = filtered_df.nlargest(20, 'Total_30day_Demand')

        # Display as styled dataframe
        display_cols = [
            'sku', 'location', 'Total_30day_Demand', 'Avg_Daily_Demand',
            'Peak_Daily_Demand', 'Recommended_Order_Qty', 'Demand_Category'
        ]

        st.dataframe(
            high_priority[display_cols].style.background_gradient(
                subset=['Total_30day_Demand', 'Recommended_Order_Qty'],
                cmap='YlOrRd'
            ),
            hide_index=True,
            use_container_width=True
        )

        # Download button
        csv = high_priority.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Download High Priority List",
            data=csv,
            file_name=f"high_priority_{selected_location}_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

    with tab2:
        st.subheader("Complete Procurement List")

        # Search box
        search = st.text_input("🔍 Search SKU", "")

        if search:
            filtered_display = filtered_df[filtered_df['sku'].str.contains(search, case=False)]
        else:
            filtered_display = filtered_df

        # Sort options
        sort_by = st.selectbox(
            "Sort by",
            ['Total_30day_Demand', 'Recommended_Order_Qty', 'Avg_Daily_Demand', 'Urgency_Score']
        )

        sorted_df = filtered_display.sort_values(sort_by, ascending=False)

        st.dataframe(
            sorted_df[display_cols],
            hide_index=True,
            use_container_width=True,
            height=400
        )

        # Download full list
        csv = sorted_df.to_csv(index=False).encode('utf-8')
        st.download_button(
            "📥 Download Complete List",
            data=csv,
            file_name=f"procurement_{selected_location}_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )

    with tab3:
        st.subheader("Critical SKUs Requiring Close Monitoring")

        # Critical SKUs: high demand + high variability
        critical = filtered_df[
            (filtered_df['Total_30day_Demand'] > filtered_df['Total_30day_Demand'].quantile(0.75)) &
            (filtered_df['Std_Demand'] > filtered_df['Std_Demand'].quantile(0.75))
        ]

        if len(critical) > 0:
            st.warning(f"⚠️ {len(critical)} critical SKUs identified - High demand with high variability")

            st.dataframe(
                critical[display_cols + ['Std_Demand']].sort_values('Total_30day_Demand', ascending=False),
                hide_index=True,
                use_container_width=True
            )

            # Visualization
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=critical['Avg_Daily_Demand'],
                y=critical['Std_Demand'],
                mode='markers+text',
                text=critical['sku'],
                textposition='top center',
                marker=dict(
                    size=critical['Total_30day_Demand'] / 10,
                    color=critical['Total_30day_Demand'],
                    colorscale='Reds',
                    showscale=True,
                    colorbar=dict(title="30-Day Demand")
                ),
                hovertemplate='<b>%{text}</b><br>Avg Daily: %{x:.1f}<br>Std Dev: %{y:.2f}<extra></extra>'
            ))

            fig.update_layout(
                title='Critical SKUs: Demand vs Variability',
                xaxis_title='Average Daily Demand',
                yaxis_title='Standard Deviation (Variability)',
                height=500
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.success("✅ No critical SKUs identified in current selection")

    with tab4:
        st.subheader("Procurement Analytics")

        col1, col2 = st.columns(2)

        with col1:
            # Demand distribution histogram
            fig = px.histogram(
                filtered_df,
                x='Total_30day_Demand',
                nbins=30,
                title='Distribution of 30-Day Demand',
                labels={'Total_30day_Demand': '30-Day Demand (units)'}
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # Safety stock analysis
            fig = px.scatter(
                filtered_df,
                x='Total_30day_Demand',
                y='Safety_Stock',
                color='Demand_Category',
                size='Std_Demand',
                hover_data=['sku'],
                title='Safety Stock vs Demand',
                labels={
                    'Total_30day_Demand': '30-Day Demand',
                    'Safety_Stock': 'Safety Stock'
                }
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)

def show_model_performance(metrics_df, feature_importance_df):
    """Model performance page"""

    st.header("📊 Model Performance Metrics")

    if metrics_df is None:
        st.warning("Model metrics not available. Please run training first.")
        return

    # Overall metrics
    st.subheader("🎯 Overall Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        avg_mae = metrics_df['mae'].mean()
        st.metric("Average MAE", f"{avg_mae:.2f}", help="Mean Absolute Error - Average prediction error in units")

    with col2:
        avg_rmse = metrics_df['rmse'].mean()
        st.metric("Average RMSE", f"{avg_rmse:.2f}", help="Root Mean Squared Error")

    with col3:
        avg_mape = metrics_df['mape'].mean()
        st.metric("Average MAPE", f"{avg_mape:.1f}%", help="Mean Absolute Percentage Error")

    st.markdown("---")

    # Performance distribution
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("MAE Distribution")
        fig = px.histogram(
            metrics_df,
            x='mae',
            nbins=30,
            title='Distribution of Model Accuracy (MAE)',
            labels={'mae': 'Mean Absolute Error'}
        )
        fig.add_vline(x=avg_mae, line_dash="dash", line_color="red", annotation_text=f"Mean: {avg_mae:.2f}")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Performance by Location")
        location_perf = metrics_df.groupby('location')['mae'].mean().reset_index()

        fig = px.bar(
            location_perf,
            x='location',
            y='mae',
            title='Average MAE by Location',
            labels={'mae': 'Mean Absolute Error', 'location': 'Location'},
            color='mae',
            color_continuous_scale='RdYlGn_r'
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Top and bottom performers
    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🏆 Top 10 Best Performing Models")
        best = metrics_df.nsmallest(10, 'mae')[['sku', 'location', 'mae', 'rmse', 'mape']]
        st.dataframe(best, hide_index=True, use_container_width=True)

    with col2:
        st.subheader("⚠️ Top 10 Models Needing Improvement")
        worst = metrics_df.nlargest(10, 'mae')[['sku', 'location', 'mae', 'rmse', 'mape']]
        st.dataframe(worst, hide_index=True, use_container_width=True)

    # Feature importance
    if feature_importance_df is not None:
        st.markdown("---")
        st.subheader("🔍 Feature Importance Analysis")

        # Average importance across all models
        avg_importance = feature_importance_df.groupby('feature')['importance'].mean().sort_values(ascending=False).head(15)

        fig = px.bar(
            x=avg_importance.values,
            y=avg_importance.index,
            orientation='h',
            title='Top 15 Most Important Features',
            labels={'x': 'Average Importance Score', 'y': 'Feature'},
            color=avg_importance.values,
            color_continuous_scale='Viridis'
        )
        fig.update_layout(height=500, showlegend=False, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

        st.info("""
        **Feature Importance Insights:**
        - Lag features (past demand) are typically most important
        - Temporal features (day of week, month) capture seasonality
        - Rolling statistics capture trends and patterns
        """)

def show_settings():
    """Settings and information page"""

    st.header("⚙️ Settings & Information")

    st.subheader("📁 Data Status")

    # Check file existence
    files_status = {
        "Forecasts": "data/processed/demand_forecasts_30days.csv",
        "Procurement Recommendations": "data/processed/procurement_recommendations.csv",
        "Model Metrics": "data/processed/model_metrics.csv",
        "Feature Importance": "data/processed/feature_importance.csv",
        "Trained Models": "models/demand_forecaster.pkl"
    }

    for name, path in files_status.items():
        if os.path.exists(path):
            file_size = os.path.getsize(path) / 1024  # KB
            mod_time = datetime.fromtimestamp(os.path.getmtime(path))
            st.success(f"✅ {name} - {file_size:.1f} KB (Updated: {mod_time.strftime('%Y-%m-%d %H:%M')})")
        else:
            st.error(f"❌ {name} - Not found")

    st.markdown("---")

    st.subheader("🔄 Refresh Data")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("🔄 Reload Data", help="Reload all data files"):
            st.cache_data.clear()
            st.success("Data cache cleared! Refresh the page to reload.")

    with col2:
        if st.button("📊 Retrain Models", help="Run training pipeline"):
            st.info("Please run: python train_demand_forecast.py")

    with col3:
        if st.button("📝 Generate Reports", help="Generate procurement reports"):
            st.info("Please run: python generate_procurement_report.py")

    st.markdown("---")

    st.subheader("📖 Documentation")

    st.markdown("""
    ### Quick Links
    - **[Demand Forecasting README](DEMAND_FORECASTING_README.md)** - Complete usage guide
    - **[System Summary](SYSTEM_SUMMARY.md)** - System overview and results
    - **[Warehouse Locations Guide](WAREHOUSE_LOCATIONS_GUIDE.md)** - Location setup

    ### Quick Commands
    ```bash
    # Update Shopify data
    python main.py

    # Train models
    python train_demand_forecast.py

    # Generate reports
    python generate_procurement_report.py

    # Run dashboard
    streamlit run streamlit_app.py
    ```

    ### About This Dashboard
    This interactive dashboard visualizes demand forecasts and procurement recommendations
    generated by XGBoost machine learning models. The forecasts are updated based on
    historical order data and include safety stock calculations.

    **Model Details:**
    - Algorithm: XGBoost Gradient Boosting
    - Features: 33 time-series features
    - Training: One model per SKU-location combination
    - Forecast Horizon: 30 days
    """)

    st.markdown("---")
    st.caption("Demand Forecasting Dashboard v1.0 | Built with Streamlit")

if __name__ == "__main__":
    main()
