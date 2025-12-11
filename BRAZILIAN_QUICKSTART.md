# Brazilian E-commerce Forecasting - Quick Start Guide

## 🚀 Quick Start

### Run the Interactive Dashboard

```bash
cd /home/ak265/Desktop/shopify-analytics
streamlit run streamlit_brazilian_dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

---

## 📊 What You'll See

### 6 Interactive Pages:

1. **📈 Overview**
   - Best model performance (XGBoost: 7.59% WMAPE)
   - Model comparison charts
   - Dataset statistics

2. **🏆 Model Comparison**
   - Detailed metrics table
   - Performance radar chart
   - XGBoost vs LSTM vs Prophet

3. **📉 Predictions Analysis**
   - Interactive forecast visualization
   - Residual analysis
   - Error distribution

4. **🔍 Feature Importance**
   - Top 20 features from XGBoost
   - Feature categories breakdown
   - Interactive feature count slider

5. **📊 EDA Insights**
   - Revenue trends over time
   - Orders vs Revenue correlation
   - Basket size distribution

6. **⚙️ Model Details**
   - Complete configuration for each model
   - Hyperparameters used
   - Architecture details

---

## 📁 Key Files

### Trained Models
```
models/brazilian/
├── xgboost_model.pkl          # 🥇 Best model (7.59% WMAPE)
├── lstm_model.keras            # 🥈 LSTM model
├── prophet_model.pkl           # 🥉 Prophet model
├── model_comparison.csv        # Performance metrics
└── test_predictions.csv        # All predictions
```

### Data Files
```
data/brazilian_processed/
├── comprehensive_featured_demand.csv   # 774 days × 171 features
├── train_data.csv                      # 541 days
├── val_data.csv                        # 116 days
└── test_data.csv                       # 117 days
```

### Notebooks (Can Re-run)
```
notebooks/
├── 01_comprehensive_eda.py              # Run EDA on all 9 datasets
├── 02_comprehensive_feature_engineering.py  # Create 170 features
└── 03_train_ensemble_models.py          # Train all 3 models
```

---

## 🔄 Re-running the Complete Pipeline

### Step 1: Comprehensive EDA
```bash
python notebooks/01_comprehensive_eda.py
```
**Output:**
- `data/brazilian_analysis/merged_transactions.csv` (113,425 records)
- `data/brazilian_analysis/daily_aggregated.csv` (634 days)

### Step 2: Feature Engineering
```bash
python notebooks/02_comprehensive_feature_engineering.py
```
**Output:**
- `data/brazilian_processed/comprehensive_featured_demand.csv` (774 days × 171 features)
- Train/val/test splits

### Step 3: Train Models
```bash
python notebooks/03_train_ensemble_models.py
```
**Output:**
- All 3 trained models
- Model comparison
- Test predictions
- Feature importance

**Time:** ~1-2 minutes total

---

## 🏆 Model Performance Summary

| Model     | MAE        | RMSE       | MAPE    | WMAPE   | Rank |
|-----------|-----------|------------|---------|---------|------|
| **XGBoost** | **$1,267.93** | **$1,995.00** | **10.92%** | **7.59%** | 🥇 |
| LSTM      | $13,098.53 | $15,103.17 | 408.53% | 96.46%  | 🥈 |
| Prophet   | $20,206.73 | $26,131.10 | 552.53% | 121.00% | 🥉 |

**XGBoost is the clear winner!**

---

## 📊 Top 5 Most Important Features

1. **daily_orders_rolling_mean_14** (26.91%)
   - 14-day rolling average of daily orders

2. **daily_orders_rolling_mean_7** (21.49%)
   - 7-day rolling average of daily orders

3. **customer_order_ratio** (9.77%)
   - Orders per customer (repeat purchase rate)

4. **avg_item_price_rolling_mean_7** (8.46%)
   - 7-day rolling average of item prices

5. **daily_revenue_rolling_max_7** (5.58%)
   - Maximum revenue in past 7 days

---

## 💡 Using the Models

### Load XGBoost Model
```python
import pickle
import pandas as pd

# Load model
with open('models/brazilian/xgboost_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Load test data
test_df = pd.read_csv('data/brazilian_processed/test_data.csv')

# Select features
import json
with open('data/brazilian_processed/comprehensive_feature_metadata.json', 'r') as f:
    metadata = json.load(f)

feature_cols = metadata['all_engineered_features']
X_test = test_df[feature_cols]

# Predict
predictions = model.predict(X_test)
print(f"Predictions: {predictions[:5]}")
```

---

## 📈 Dataset Statistics

- **Total Days:** 774 (Sept 2016 - Oct 2018)
- **Total Transactions:** 113,425
- **Total Orders:** 99,441
- **Total Revenue:** $13.6M
- **Unique Products:** 32,951
- **Unique Customers:** 99,441
- **Product Categories:** 71

---

## 🎯 Key Insights

1. **Rolling averages** are the most predictive features
2. **Customer behavior patterns** (order ratios) matter significantly
3. **Recent history** (7-14 days) more important than distant history
4. **XGBoost** vastly outperforms deep learning for this use case
5. **7.59% WMAPE** indicates production-ready accuracy

---

## ⚠️ Requirements

Already installed:
- pandas
- numpy
- xgboost
- tensorflow/keras
- prophet
- plotly
- streamlit
- scikit-learn

---

## 🐛 Troubleshooting

### Dashboard won't start?
```bash
pip install streamlit plotly -q
streamlit run streamlit_brazilian_dashboard.py
```

### Models missing?
```bash
python notebooks/03_train_ensemble_models.py
```

### Data missing?
```bash
python notebooks/01_comprehensive_eda.py
python notebooks/02_comprehensive_feature_engineering.py
```

---

## 📧 Summary

✅ **All 9 datasets** analyzed and merged
✅ **170 features** engineered from scratch
✅ **3 models** trained with hyperparameter tuning
✅ **7.59% WMAPE** - Production-ready accuracy
✅ **Interactive dashboard** - 6 pages of visualizations
✅ **Complete documentation** - Ready to deploy

**Total Time to Run:** < 2 minutes
**Dashboard Launch:** `streamlit run streamlit_brazilian_dashboard.py`

---

**Enjoy your forecasting dashboard! 🎉**
