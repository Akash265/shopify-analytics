# Shopify Analytics Project

Analytics platform for Shopify store data analysis and supply chain optimization.

## Setup

1. Clone the repository
2. Create virtual environment: `python -m venv venv`
3. Activate virtual environment: `source venv/bin/activate` (or `venv\Scripts\activate` on Windows)
4. Install dependencies: `pip install -r requirements.txt`
5. Configure `.env` file with Shopify credentials
6. Run: `python main.py`

## Project Structure

```
shopify-analytics/
├── src/
│   ├── api/              # Shopify API client
│   ├── models/           # Data models
│   ├── services/         # Data extraction and processing
│   ├── analytics/        # Analytics modules
│   └── utils/            # Helper functions
├── data/
│   ├── raw/              # Raw data from Shopify
│   ├── processed/        # Cleaned data
│   └── reports/          # Analysis outputs
├── notebooks/            # Jupyter notebooks for analysis
├── tests/                # Unit tests
├── config/               # Configuration files
├── .env                  # Environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

## Usage

### Extract data:

```bash
python main.py
```

### Jupyter notebook analysis:

```bash
jupyter notebook notebooks/01_exploratory_analysis.ipynb
```

## Configuration

The `.env` file should contain:

```env
SHOP_DOMAIN=your-store.myshopify.com
ACCESS_TOKEN=your_access_token
API_VERSION=2024-10
ENVIRONMENT=development
LOG_LEVEL=INFO
```

## Features

### Data Extraction
- ✅ Shopify API integration with fulfillment location tracking
- ✅ Automated data extraction (orders, products, line items)
- ✅ Warehouse/fulfillment location mapping
- ✅ Data storage in CSV format

### Machine Learning & Forecasting
- ✅ **XGBoost demand forecasting** - SKU-level predictions by warehouse location
- ✅ **30-day forecasts** - Predict future inventory needs
- ✅ **Advanced feature engineering** - 33+ time-series features
- ✅ **Automated procurement recommendations** - Order quantities with safety stock
- ✅ **Model evaluation** - MAE, RMSE, MAPE metrics

### Analytics & Reporting
- ✅ **Interactive Streamlit dashboard** - Web-based visualization
- ✅ Jupyter notebooks for exploratory analysis
- ✅ Procurement reports by location
- ✅ High-priority SKU identification
- ✅ Critical SKU monitoring (high demand + variability)
- ✅ Weekly demand forecasts
- ✅ Model performance tracking

### Architecture
- ✅ Extensible analytics modules
- ✅ FastAPI support for future API development
- ✅ Scalable ML pipeline

## Quick Start

### 1. Data Extraction
```bash
# Extract data from Shopify (includes fulfillment locations)
python main.py
```

### 2. Demand Forecasting (NEW! 🚀)
```bash
# Generate historical training data (first time only)
python generate_historical_demand_data.py

# Train XGBoost forecasting models
python train_demand_forecast.py

# Generate procurement recommendations
python generate_procurement_report.py
```

### 3. Interactive Dashboard (🆕 Streamlit)
```bash
# Launch interactive web dashboard
./run_dashboard.sh
# or
streamlit run streamlit_app.py
```
Opens at: http://localhost:8501

### 4. Analysis & Visualization (Jupyter)
```bash
# Exploratory data analysis
jupyter notebook notebooks/01_exploratory_analysis.ipynb

# Demand forecasting analysis
jupyter notebook notebooks/02_demand_forecasting_analysis.ipynb
```

## Key Output Files

### Forecasts
- `data/processed/demand_forecasts_30days.csv` - 30-day SKU demand predictions
- `models/demand_forecaster.pkl` - Trained XGBoost models

### Procurement Reports
- `data/processed/procurement_recommendations.csv` - Full procurement report
- `data/processed/high_priority_procurement.csv` - Top 20 priority SKUs
- `data/processed/procurement_Main_Warehouse.csv` - Location-specific reports

### Analytics
- `data/processed/model_metrics.csv` - Model performance metrics
- `data/processed/feature_importance.csv` - Feature rankings

## Documentation

- **[DEMAND_FORECASTING_README.md](DEMAND_FORECASTING_README.md)** - Complete forecasting guide
- **[STREAMLIT_DASHBOARD_GUIDE.md](STREAMLIT_DASHBOARD_GUIDE.md)** - 🆕 Interactive dashboard guide
- **[DASHBOARD_CSS_FIX.md](DASHBOARD_CSS_FIX.md)** - 🆕 CSS visibility fix documentation
- **[SYSTEM_SUMMARY.md](SYSTEM_SUMMARY.md)** - System overview and results
- **[WAREHOUSE_LOCATIONS_GUIDE.md](WAREHOUSE_LOCATIONS_GUIDE.md)** - Location setup guide

## Next Steps

1. ✅ Extract Shopify data with fulfillment locations
2. ✅ Train demand forecasting models
3. ✅ Generate procurement recommendations
4. 📊 Review forecasts and plan inventory orders
5. 🔄 Set up weekly automated retraining
6. 📈 Build custom analytics modules in `src/analytics/`
7. 🚀 Integrate with FastAPI backend
8. 📱 Create React dashboard for visualization

## Troubleshooting

### Import errors:

```bash
# Ensure virtual environment is activated
# Reinstall dependencies
pip install -r requirements.txt --force-reinstall
```

### Shopify API fails:

- Verify credentials in `.env`
- Check API scopes in Shopify Admin
- Ensure access token is valid

## License

MIT
