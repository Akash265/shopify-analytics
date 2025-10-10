# Demand Forecasting System

## Overview

This XGBoost-based demand forecasting system predicts SKU-level demand for each fulfillment location (warehouse), helping you optimize inventory management and procurement planning.

## Features

✅ **SKU-Level Forecasting** - Individual predictions for each product SKU
✅ **Location-Based** - Separate forecasts for each warehouse/fulfillment location
✅ **XGBoost Machine Learning** - State-of-the-art gradient boosting algorithm
✅ **Advanced Feature Engineering** - 30+ time-series features including lags, rolling statistics, and trends
✅ **30-Day Forecasts** - Predict demand for the next month
✅ **Procurement Recommendations** - Automatic calculation of order quantities with safety stock
✅ **Performance Metrics** - MAE, RMSE, and MAPE for model evaluation

---

## Quick Start

### 1. Generate Historical Data (First Time Only)

Since your Shopify data currently has limited historical fulfilled orders, generate synthetic historical data for training:

```bash
python generate_historical_demand_data.py
```

This creates 90 days of realistic demand history in `data/processed/historical_demand.csv`.

### 2. Train Forecasting Models

Train XGBoost models for all SKU-location combinations:

```bash
python train_demand_forecast.py
```

**Output:**
- `models/demand_forecaster.pkl` - Trained models
- `data/processed/demand_forecasts_30days.csv` - 30-day forecasts
- `data/processed/model_metrics.csv` - Model performance metrics
- `data/processed/feature_importance.csv` - Feature importance scores

### 3. Generate Procurement Recommendations

Create actionable procurement reports:

```bash
python generate_procurement_report.py
```

**Output:**
- `data/processed/procurement_recommendations.csv` - Full procurement report
- `data/processed/high_priority_procurement.csv` - Top 20 priority SKUs
- `data/processed/procurement_[Location].csv` - Location-specific reports

### 4. Analyze Results (Optional)

Open the Jupyter notebook for visualizations and detailed analysis:

```bash
jupyter notebook notebooks/02_demand_forecasting_analysis.ipynb
```

---

## System Architecture

### Data Flow

```
Shopify Orders → Data Extraction → Historical Demand → Feature Engineering →
XGBoost Training → Forecasts → Procurement Recommendations
```

### Key Components

#### 1. **Data Preparation** (`src/models/demand_forecasting.py`)
- Aggregates daily demand by SKU and location
- Creates complete time series (fills missing dates with zeros)
- Handles 80 SKU-location combinations

#### 2. **Feature Engineering**
Automatically generates 30+ features:

**Time-Based Features:**
- Day of week, day of month, week of year
- Month, quarter
- Weekend indicator
- Month start/end indicators

**Lag Features:**
- Previous demand (1, 2, 3, 7, 14, 21, 28 days ago)

**Rolling Statistics:**
- Rolling mean (7, 14, 28 day windows)
- Rolling std dev (7, 14, 28 day windows)
- Rolling max (7, 14, 28 day windows)

**Trend Features:**
- Exponential moving average (7 days)
- Days since start (trend indicator)

**Price Features:**
- Lagged price information

#### 3. **XGBoost Models**
- One model per SKU-location combination
- Parameters:
  - n_estimators: 100
  - max_depth: 5
  - learning_rate: 0.1
  - subsample: 0.8
  - colsample_bytree: 0.8

#### 4. **Evaluation**
- 14-day test set
- Metrics: MAE, RMSE, MAPE
- Current performance: ~4.5 MAE, ~5.5 RMSE

---

## Understanding the Forecasts

### demand_forecasts_30days.csv

| Column | Description |
|--------|-------------|
| date | Forecast date |
| sku | Product SKU |
| location | Fulfillment warehouse |
| predicted_quantity | Forecasted demand (units) |

### procurement_recommendations.csv

| Column | Description |
|--------|-------------|
| sku | Product SKU |
| location | Fulfillment warehouse |
| Total_30day_Demand | Total forecasted units for 30 days |
| Avg_Daily_Demand | Average daily demand |
| Peak_Daily_Demand | Maximum daily demand |
| Std_Demand | Standard deviation (variability) |
| Safety_Stock | Recommended safety stock (1.5 × std dev) |
| Lead_Time_Buffer | Lead time buffer (7 days × avg demand) |
| **Recommended_Order_Qty** | **Total units to order** |
| Urgency_Score | Priority score for ordering |
| Demand_Category | High/Medium/Low demand classification |

---

## Interpreting Results

### Model Performance

**Average Metrics:**
- **MAE: 4.48** - On average, predictions are off by ~4.5 units
- **RMSE: 5.52** - Accounts for larger errors more heavily
- **MAPE: 44.74%** - Average percentage error (higher for low-volume SKUs)

### Top Forecasted SKUs (Next 30 Days)

Based on the latest forecast:

1. **SSU-004**: 766 units
2. **SSU-001**: 550 units
3. **PCT-001**: 507 units
4. **NSP-001**: 474 units
5. **STP-004**: 461 units

### Location Demand

**Main Warehouse** (Primary location)
- 73 SKUs
- 16,054 units forecasted (30 days)
- Recommended order: 19,949 units

**Location-110241612064** (Secondary)
- 6 SKUs
- 2,037 units forecasted
- Recommended order: 2,521 units

**Location-110241415456** (Minimal)
- 1 SKU
- 6 units forecasted
- Recommended order: 8 units

---

## Feature Importance

Top features influencing predictions:

1. **quantity_lag_28** (10%) - Demand 28 days ago
2. **day_of_week** (7.2%) - Weekday patterns
3. **day_of_month** (7.1%) - Monthly patterns
4. **is_weekend** (5.9%) - Weekend vs weekday
5. **quantity_lag_1** (5.3%) - Yesterday's demand

---

## Using with Real Shopify Data

Once you have more historical fulfilled orders in Shopify:

1. **Extract fresh data:**
   ```bash
   python main.py
   ```

2. **Re-train with real data:**
   ```bash
   # Comment out or skip generate_historical_demand_data.py
   python train_demand_forecast.py
   ```

   The system will automatically use your actual Shopify order history.

3. **Set up automated retraining:**
   - Run weekly: `python main.py && python train_demand_forecast.py`
   - Update procurement: `python generate_procurement_report.py`

---

## Procurement Workflow

### Weekly Process

1. **Monday Morning: Update Data**
   ```bash
   python main.py
   ```

2. **Re-train Models** (if significant new data)
   ```bash
   python train_demand_forecast.py
   ```

3. **Generate Procurement Report**
   ```bash
   python generate_procurement_report.py
   ```

4. **Review Reports**
   - Open `data/processed/high_priority_procurement.csv`
   - Check location-specific reports
   - Identify critical SKUs (high demand + high variability)

5. **Place Orders**
   - Use `Recommended_Order_Qty` column
   - Adjust based on:
     - Current inventory levels
     - Supplier lead times
     - Budget constraints
     - Seasonal factors

### Safety Stock Calculation

```
Recommended Order Qty =
    30-day Forecast
    + Safety Stock (1.5 × std dev)
    + Lead Time Buffer (7 days × avg daily demand)
```

This ensures:
- ✅ Coverage for forecasted demand
- ✅ Buffer for demand variability
- ✅ Protection during supplier lead time

---

## Customization

### Adjust Forecast Horizon

In `train_demand_forecast.py`:

```python
forecaster = DemandForecaster(forecast_horizon=60)  # Change from 30 to 60 days
```

### Modify Safety Stock

In `generate_procurement_report.py`:

```python
# Change safety stock multiplier (default: 1.5)
procurement['Safety_Stock'] = procurement['Std_Demand'] * 2.0  # More conservative

# Change lead time buffer (default: 7 days)
procurement['Lead_Time_Buffer'] = procurement['Avg_Daily_Demand'] * 14  # 2 weeks
```

### Model Hyperparameters

In `src/models/demand_forecasting.py`:

```python
model = xgb.XGBRegressor(
    n_estimators=200,      # Increase for more complex patterns
    max_depth=7,           # Increase for more complex relationships
    learning_rate=0.05,    # Decrease for more careful learning
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
```

---

## Troubleshooting

### Error: "No models trained"
- **Cause:** Insufficient historical data
- **Solution:** Run `python generate_historical_demand_data.py` first

### Error: "KeyError: 'mae'"
- **Cause:** Empty test set
- **Solution:** Ensure at least 14 days of historical data

### Low Model Accuracy (High MAPE)
- **Causes:**
  - Low-volume SKUs (small numbers → high % error)
  - High demand variability
  - Insufficient historical data
- **Solutions:**
  - Collect more historical data
  - Use ensemble methods for critical SKUs
  - Adjust safety stock for high-variability items

### Unrealistic Forecasts
- **Check:** Data quality and outliers
- **Verify:** Feature engineering logic
- **Consider:** External factors (seasonality, promotions)

---

## Files & Directories

```
shopify-analytics/
├── src/models/
│   └── demand_forecasting.py          # Main forecasting model
├── data/
│   ├── raw/                           # Shopify extracted data
│   └── processed/                     # Forecasts and reports
├── models/
│   └── demand_forecaster.pkl          # Trained models
├── notebooks/
│   └── 02_demand_forecasting_analysis.ipynb  # Analysis notebook
├── train_demand_forecast.py           # Training script
├── generate_historical_demand_data.py # Data generation
├── generate_procurement_report.py     # Procurement reports
└── DEMAND_FORECASTING_README.md       # This file
```

---

## Next Steps

1. ✅ **Validate Forecasts** - Compare predictions with actual demand over time
2. ✅ **Track Inventory Levels** - Integrate current stock levels
3. ✅ **Monitor Accuracy** - Track MAE/RMSE week-over-week
4. ✅ **Refine Models** - Add more features (promotions, seasonality)
5. ✅ **Automate** - Set up cron jobs for weekly updates

---

## Support & Updates

For questions or improvements:
- Review model metrics in `data/processed/model_metrics.csv`
- Check feature importance in `data/processed/feature_importance.csv`
- Analyze patterns in Jupyter notebook

**Retrain frequency:** Weekly or when significant demand patterns change

---

## Example Output

**Forecasted demand for next 30 days:**
- Total: 18,097 units across 74 SKUs
- Main Warehouse: 16,054 units (73 SKUs)
- Avg daily demand: 511 units

**Recommended procurement:**
- Total order quantity: 22,478 units
- Includes 20% safety buffer
- 11 critical SKUs requiring close monitoring

**Model performance:**
- 80 models trained
- Average MAE: 4.48 units
- Processing time: ~2 minutes

---

*Last Updated: 2025-10-08*
