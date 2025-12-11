# 🚀 Quick Start Guide - MVP

**Get your demand forecasting system running in 5 minutes!**

---

## Prerequisites

- Python 3.8+
- Shopify store with Admin API access
- Shopify Admin API access token

---

## Step-by-Step Setup

### 1. Install Dependencies (1 minute)

```bash
# Install all required packages
pip install -r requirements_mvp.txt
```

### 2. Configure Shopify Credentials (30 seconds)

Edit `config/settings.py`:

```python
SHOP_DOMAIN = "your-store.myshopify.com"
ACCESS_TOKEN = "shpat_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
API_VERSION = "2024-01"
```

### 3. Extract Data (2 minutes)

```bash
# Extract 90 days of historical data from Shopify
python extract_shopify_data.py
```

**What this does:**
- Fetches orders, inventory, products from Shopify
- Creates historical demand aggregations
- Saves everything to `data/processed/`

### 4. Train Models (2 minutes)

```bash
# Train XGBoost + Prophet ensemble models
python train_ensemble.py
```

**What this does:**
- Engineers 50+ features
- Trains XGBoost and Prophet models
- Generates 30-day forecasts
- Saves models to `models/`

### 5. Launch Dashboard (30 seconds)

#### Option A: Full Stack (API + Dashboard)

**Terminal 1 - Start API:**
```bash
python api_server.py
```

**Terminal 2 - Start Dashboard:**
```bash
streamlit run streamlit_app_mvp.py
```

#### Option B: Dashboard Only (Using Cached Data)

```bash
streamlit run streamlit_app_mvp.py
```

---

## 🎉 You're Done!

### Access Your System

- **Dashboard**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs
- **API Health**: http://localhost:8000/health

### What You Can Do Now

1. **View Forecasts** - See 30-day demand predictions
2. **Analyze Performance** - Check model accuracy metrics
3. **Monitor Inventory** - Track current stock levels
4. **Generate Custom Forecasts** - Use API to forecast specific SKUs
5. **Export Data** - Download forecasts as CSV

---

## 📊 Using the Dashboard

### Home Page
- Overview of forecasting system
- Quick stats and metrics
- Recent forecast summary

### Data Management
- Extract fresh data from Shopify
- View raw data (orders, inventory, products)
- Check data quality and status

### Model Training
- Train new models with custom parameters
- Monitor training progress
- View training status

### Forecasting
- Generate forecasts for specific SKUs/locations
- Visualize demand trends
- Export forecast data

### Analytics
- Model performance metrics (MAE, RMSE, MAPE)
- Best/worst performing models
- Current inventory status
- Low stock alerts

### Settings
- API configuration
- Model parameters
- Cache management
- Documentation

---

## 🔌 Using the API

### Generate Forecast for Specific SKU

```bash
curl -X POST "http://localhost:8000/forecast" \
  -H "Content-Type: application/json" \
  -d '{
    "sku": "ABC-123",
    "forecast_days": 30
  }'
```

### Get Model Metrics

```bash
curl http://localhost:8000/metrics
```

### Check System Health

```bash
curl http://localhost:8000/health
```

### Full API Documentation

Visit: http://localhost:8000/docs

---

## 🔄 Daily Workflow

### Recommended Schedule

**Daily** (Automated):
```bash
# Extract latest data
python extract_shopify_data.py
```

**Weekly** (When demand patterns change):
```bash
# Retrain models
python train_ensemble.py
```

**As Needed**:
- Use dashboard to view forecasts
- Download procurement recommendations
- Monitor inventory levels

---

## 📁 Output Files

After running the quick start, you'll have:

```
data/processed/
├── orders.csv                     # Historical orders
├── line_items.csv                 # Order line items
├── inventory.csv                  # Current inventory levels
├── locations.csv                  # Fulfillment locations
├── historical_demand.csv          # Aggregated daily demand
├── demand_features.csv            # Engineered features
├── demand_forecasts_30days.csv    # 30-day forecasts
├── model_metrics.csv              # Model performance
└── feature_importance.csv         # Feature importance scores

models/
└── ensemble_forecaster.pkl        # Trained XGBoost + Prophet models
```

---

## ⚡ Command Cheat Sheet

```bash
# Extract data from Shopify
python extract_shopify_data.py

# Train ensemble models
python train_ensemble.py

# Start API server
python api_server.py

# Start dashboard (with API)
streamlit run streamlit_app_mvp.py

# Start dashboard (standalone)
streamlit run streamlit_app.py
```

---

## 🐛 Troubleshooting

### "No historical demand data found"

**Solution**: Run data extraction first
```bash
python extract_shopify_data.py
```

### "API Connection Failed"

**Solution**: Start API server
```bash
python api_server.py
```

### "Shopify Authentication Error"

**Solution**: Check credentials in `config/settings.py`
- Verify `SHOP_DOMAIN`
- Verify `ACCESS_TOKEN`
- Check API permissions

### "Module not found"

**Solution**: Install dependencies
```bash
pip install -r requirements_mvp.txt
```

---

## 📈 Expected Results

After training, you should see:

- **Models Trained**: 50-100+ (depends on SKU-location combinations)
- **Average MAE**: 3-5 units (prediction error)
- **Average RMSE**: 4-6 units
- **Average MAPE**: 30-50% (typical for retail)

**These are good results for retail demand forecasting!**

---

## 🎯 Success Checklist

- [ ] Dependencies installed
- [ ] Shopify credentials configured
- [ ] Data extracted from Shopify
- [ ] Models trained successfully
- [ ] API server running (optional)
- [ ] Dashboard accessible
- [ ] Forecasts generated
- [ ] Performance metrics acceptable

---

## 📚 Next Steps

1. **Review Forecasts** - Check if predictions make sense
2. **Customize Parameters** - Adjust ensemble weights, forecast horizon
3. **Integrate with Procurement** - Use forecasts for ordering
4. **Automate** - Set up scheduled data extraction & training
5. **Monitor** - Track forecast accuracy over time

---

## 🆘 Need Help?

1. Check API documentation: http://localhost:8000/docs
2. Review [MVP_README.md](MVP_README.md) for detailed info
3. Check console logs for error messages
4. Verify all files in `data/processed/` exist

---

**🎉 Congratulations! Your demand forecasting MVP is ready!**

*Total setup time: ~5 minutes*
