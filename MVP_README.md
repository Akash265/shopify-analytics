# Shopify Demand Forecasting MVP

**XGBoost + Prophet Ensemble with GraphQL Data Integration**

## 🚀 Overview

A complete MVP for demand forecasting that integrates with Shopify GraphQL Admin API to extract real-time data, trains ensemble machine learning models (XGBoost + Prophet), and provides forecasts through a REST API with an interactive Streamlit dashboard.

## ✨ Key Features

### 1. **Shopify GraphQL Data Ingestion**
- Real-time data extraction from Shopify Admin API
- Comprehensive data retrieval:
  - Inventory levels (available, committed, incoming)
  - Product variants with pricing
  - Historical orders with fulfillment details
  - Multi-location inventory tracking
  - Customer purchase patterns

### 2. **Advanced Feature Engineering**
- **50+ engineered features:**
  - **Lag Features**: 1, 2, 3, 7, 14, 21, 28-day lags
  - **Rolling Statistics**: Mean, std, max, min (7, 14, 28-day windows)
  - **Temporal Features**: Day of week, month, quarter, weekend indicators
  - **Cyclical Encoding**: Sine/cosine transformations for temporal patterns
  - **Exponential Moving Averages**: 7, 14, 28-day EMAs
  - **Trend Features**: Days since start, growth indicators

### 3. **Ensemble Forecasting Model**
- **XGBoost** (60% weight): Gradient boosting for pattern recognition
- **Prophet** (40% weight): Time series decomposition for seasonality
- SKU-level predictions by fulfillment location
- Configurable forecast horizon (7-90 days)
- Automated model evaluation (MAE, RMSE, MAPE)

### 4. **REST API**
- FastAPI backend with comprehensive endpoints
- Real-time forecast generation
- Model training & evaluation
- Data extraction management
- Performance metrics tracking

### 5. **Interactive Dashboard**
- Streamlit-based UI with API integration
- Real-time data management
- Model training interface
- Forecast visualization
- Performance analytics
- Inventory monitoring

---

## 📋 Prerequisites

1. **Python 3.8+**
2. **Shopify Store** with Admin API access
3. **Shopify Admin API Access Token**
4. **API Permissions**:
   - `read_inventory`
   - `read_products`
   - `read_orders`
   - `read_locations`

---

## 🛠️ Installation

### 1. Clone Repository

```bash
cd shopify-analytics
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements_mvp.txt
```

### 4. Configure Shopify Credentials

Create/update `.env` file:

```env
SHOP_DOMAIN=your-store.myshopify.com
ACCESS_TOKEN=shpat_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
API_VERSION=2024-01
```

Or update `config/settings.py`:

```python
SHOP_DOMAIN = "your-store.myshopify.com"
ACCESS_TOKEN = "shpat_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
API_VERSION = "2024-01"
```

---

## 🚀 Quick Start

### Option 1: Using the Dashboard (Recommended)

#### Step 1: Start the API Server

```bash
python api_server.py
```

Or with uvicorn:

```bash
uvicorn api_server:app --reload --host 0.0.0.0 --port 8000
```

API will be available at: `http://localhost:8000`
API documentation: `http://localhost:8000/docs`

#### Step 2: Start the Streamlit Dashboard

In a new terminal:

```bash
streamlit run streamlit_app_mvp.py
```

Dashboard will open at: `http://localhost:8501`

#### Step 3: Extract Data

1. Navigate to **📊 Data Management**
2. Configure extraction settings (default: 90 days)
3. Click **"Extract Data from Shopify"**
4. Wait for extraction to complete

#### Step 4: Train Models

1. Go to **🤖 Model Training**
2. Configure training parameters
3. Click **"Start Training"**
4. Monitor training progress

#### Step 5: Generate Forecasts

1. Visit **🔮 Forecasting**
2. Select SKU/Location (optional)
3. Set forecast horizon
4. Click **"Generate Forecast"**
5. View and download results

---

### Option 2: Using Python Scripts Directly

#### 1. Extract Data

```python
from src.api.shopify_graphql_client import shopify_graphql_client

# Extract comprehensive dataset
dataset = shopify_graphql_client.extract_complete_dataset(
    days_back=90,
    include_inventory=True,
    include_products=True,
    include_orders=True
)

# Transform to DataFrames
processed = shopify_graphql_client.transform_to_dataframes(dataset)

# Save to CSV
for name, df in processed.items():
    df.to_csv(f'data/processed/{name}.csv', index=False)
```

#### 2. Train Ensemble Models

```python
from src.models.ensemble_forecaster import EnsembleForecaster, FeatureEngineer
import pandas as pd

# Load historical demand
demand_df = pd.read_csv('data/processed/line_items.csv')

# Aggregate daily demand
daily_demand = demand_df.groupby(
    [demand_df['order_date'].dt.date, 'sku', 'fulfillment_location']
)['quantity'].sum().reset_index()
daily_demand.columns = ['date', 'sku', 'location', 'quantity']

# Initialize forecaster
forecaster = EnsembleForecaster(forecast_horizon=30)

# Prepare data
complete_ts = forecaster.prepare_data(daily_demand)

# Engineer features
feature_engineer = FeatureEngineer()
featured_df = feature_engineer.engineer_all_features(
    complete_ts,
    target_col='quantity',
    date_col='date',
    group_cols=['sku', 'location']
)

# Train/test split
train_df = featured_df[featured_df['date'] <= '2024-10-01']
test_df = featured_df[featured_df['date'] > '2024-10-01']

# Get feature columns
feature_cols = [col for col in featured_df.columns
                if col not in ['date', 'sku', 'location', 'quantity']]

# Train ensemble
forecaster.train_ensemble(train_df, feature_cols)

# Evaluate
metrics = forecaster.evaluate(test_df, feature_cols)

# Generate forecasts
forecasts = forecaster.forecast(featured_df, feature_cols, forecast_days=30)

# Save
forecaster.save_models('models/ensemble_forecaster.pkl')
forecasts.to_csv('data/processed/forecasts.csv', index=False)
```

#### 3. Generate Forecasts via API

```python
import requests

# Generate forecast
response = requests.post(
    'http://localhost:8000/forecast',
    json={
        'sku': 'ABC-123',  # Optional
        'location': 'Main Warehouse',  # Optional
        'forecast_days': 30
    }
)

forecasts = response.json()
```

---

## 📊 API Endpoints

### Health Check
```http
GET /health
```

### Data Extraction
```http
POST /data/extract
Content-Type: application/json

{
    "days_back": 90,
    "include_inventory": true,
    "include_products": true,
    "include_orders": true
}
```

### Train Models
```http
POST /train
Content-Type: application/json

{
    "days_back": 90,
    "forecast_horizon": 30
}
```

### Training Status
```http
GET /train/status
```

### Generate Forecast
```http
POST /forecast
Content-Type: application/json

{
    "sku": "ABC-123",  // Optional
    "location": "Main Warehouse",  // Optional
    "forecast_days": 30
}
```

### Get Metrics
```http
GET /metrics
```

### Forecast Summary
```http
GET /forecasts/summary
```

### Current Inventory
```http
GET /inventory/current
```

---

## 📁 Project Structure

```
shopify-analytics/
├── api_server.py                      # FastAPI REST API server
├── streamlit_app_mvp.py              # Streamlit dashboard
├── requirements_mvp.txt              # Python dependencies
├── MVP_README.md                     # This file
│
├── config/
│   ├── settings.py                   # Configuration
│   └── location_mapping.py           # Location mappings
│
├── src/
│   ├── api/
│   │   ├── shopify_client.py        # REST API client (legacy)
│   │   └── shopify_graphql_client.py # GraphQL client (NEW)
│   │
│   ├── models/
│   │   ├── demand_forecasting.py    # XGBoost-only forecaster
│   │   └── ensemble_forecaster.py   # XGBoost + Prophet ensemble (NEW)
│   │
│   └── services/
│       └── data_extractor.py        # Data extraction utilities
│
├── data/
│   ├── raw/                          # Raw Shopify data
│   └── processed/                    # Processed datasets
│       ├── inventory.csv
│       ├── orders.csv
│       ├── line_items.csv
│       ├── locations.csv
│       ├── historical_demand.csv
│       └── demand_forecasts_30days.csv
│
└── models/
    └── ensemble_forecaster.pkl       # Trained models
```

---

## 🔧 Configuration

### Ensemble Weights

Modify in `ensemble_forecaster.py`:

```python
ensemble_weights = {
    'xgboost': 0.6,  # 60% weight
    'prophet': 0.4   # 40% weight
}
```

### XGBoost Parameters

```python
xgb.XGBRegressor(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8
)
```

### Prophet Parameters

```python
Prophet(
    yearly_seasonality=False,
    weekly_seasonality=True,
    daily_seasonality=False,
    seasonality_mode='multiplicative',
    changepoint_prior_scale=0.05
)
```

---

## 📈 Performance Metrics

The system tracks:

- **MAE** (Mean Absolute Error): Average prediction error in units
- **RMSE** (Root Mean Squared Error): Penalizes larger errors
- **MAPE** (Mean Absolute Percentage Error): Percentage error

Example output:
```
Ensemble Performance:
- Average MAE: 3.82
- Average RMSE: 4.95
- Average MAPE: 38.24%
```

---

## 🎯 Use Cases

1. **Inventory Optimization**
   - Predict stock requirements
   - Reduce overstock/stockouts
   - Multi-location planning

2. **Procurement Planning**
   - Calculate order quantities
   - Lead time buffer
   - Safety stock recommendations

3. **Business Intelligence**
   - Demand trend analysis
   - Seasonal pattern detection
   - SKU performance tracking

4. **Automated Workflows**
   - API integration with procurement systems
   - Scheduled forecast updates
   - Alert notifications for critical SKUs

---

## 🔄 Automation

### Schedule Regular Updates

Use cron (Linux/Mac) or Task Scheduler (Windows):

```bash
# Daily at 2 AM: Extract data and retrain
0 2 * * * cd /path/to/shopify-analytics && python -c "from src.api.shopify_graphql_client import shopify_graphql_client; shopify_graphql_client.extract_complete_dataset()"
```

### Python Scheduler

```python
import schedule
import time

def daily_update():
    # Extract data
    dataset = shopify_graphql_client.extract_complete_dataset(days_back=90)

    # Train models
    # ... (training code)

    # Generate forecasts
    # ... (forecast code)

schedule.every().day.at("02:00").do(daily_update)

while True:
    schedule.run_pending()
    time.sleep(60)
```

---

## 🐛 Troubleshooting

### API Connection Issues

```bash
# Check if API is running
curl http://localhost:8000/health

# Check logs
python api_server.py  # View console output
```

### Shopify Authentication Errors

1. Verify access token in `.env` or `config/settings.py`
2. Check API permissions in Shopify Admin
3. Ensure API version is compatible

### Model Training Fails

1. Check if historical data exists:
   ```bash
   ls -la data/processed/
   ```

2. Ensure minimum 30 days of data
3. Verify data quality (no all-zero columns)

### Memory Issues

For large datasets:
- Reduce `days_back` parameter
- Process data in batches
- Increase system RAM allocation

---

## 📚 Additional Resources

### GraphQL Objects Used

- `inventoryItems` - SKU inventory tracking
- `inventoryLevels` - Location-specific quantities
- `orders` - Historical sales data
- `products` - Product catalog
- `locations` - Fulfillment centers

### Feature Engineering Details

**Lag Features** capture historical patterns:
- Short-term: 1, 2, 3-day lags
- Weekly: 7-day lag
- Bi-weekly: 14-day lag
- Monthly: 28-day lag

**Rolling Features** capture trends:
- Mean: Average demand over window
- Std: Demand variability
- Max/Min: Demand range

**Temporal Features** capture seasonality:
- Day of week: Weekday patterns
- Month: Seasonal trends
- Quarter: Quarterly cycles

---

## 🚧 Future Enhancements

- [ ] External factors (holidays, promotions, weather)
- [ ] Multi-step ahead forecasting
- [ ] Probabilistic forecasting (confidence intervals)
- [ ] AutoML hyperparameter tuning
- [ ] Real-time forecast updates
- [ ] Email/Slack notifications
- [ ] Multi-currency support
- [ ] A/B testing for model selection
- [ ] Explainable AI (SHAP values)

---

## 📝 License

MIT License - feel free to use and modify for your needs.

---

## 🤝 Support

For issues or questions:
1. Check API documentation: `http://localhost:8000/docs`
2. Review logs in console output
3. Verify Shopify credentials
4. Ensure all dependencies installed

---

## 🎉 Success Criteria

After completing the quick start, you should have:

✅ Data extracted from Shopify (orders, inventory, products)
✅ Ensemble models trained (XGBoost + Prophet)
✅ 30-day forecasts generated for all SKUs
✅ Performance metrics < 5.0 MAE
✅ REST API running and accessible
✅ Interactive dashboard operational

---

**Built with ❤️ using FastAPI, XGBoost, Prophet, and Streamlit**

*Last Updated: 2025-10-20*
