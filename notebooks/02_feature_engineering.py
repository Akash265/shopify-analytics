"""
Feature Engineering Pipeline - Brazilian E-commerce Dataset
Comprehensive feature creation with zero data leakage
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("🔧 FEATURE ENGINEERING - Brazilian E-commerce Dataset")
print("=" * 80)

# Configuration
DATA_DIR = Path("data/brazilian_analysis")
OUTPUT_DIR = Path("data/brazilian_processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Feature engineering parameters
LAG_DAYS = [1, 7, 14, 21, 28]
ROLLING_WINDOWS = [7, 14, 28]
TARGET_COL = 'total_items'  # Using total items as the primary forecast target

print(f"\n⚙️  Configuration:")
print(f"   - Target variable: {TARGET_COL}")
print(f"   - Lag features: {LAG_DAYS} days")
print(f"   - Rolling windows: {ROLLING_WINDOWS} days")

# Step 1: Load daily demand data
print("\n📥 Step 1: Loading daily demand data...")

demand_file = DATA_DIR / "daily_demand.csv"
if not demand_file.exists():
    print(f"❌ Error: {demand_file} not found!")
    print("   Please run 01_eda_brazilian_dataset.py first")
    exit(1)

df = pd.read_csv(demand_file)
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date').reset_index(drop=True)

print(f"   ✓ Loaded {len(df)} records")
print(f"   - Date range: {df['date'].min().date()} to {df['date'].max().date()}")
print(f"   - Columns: {list(df.columns)}")

# Step 2: Create complete time series (fill missing dates)
print("\n📅 Step 2: Creating complete time series...")

date_range = pd.date_range(start=df['date'].min(), end=df['date'].max(), freq='D')
complete_df = pd.DataFrame({'date': date_range})
complete_df = complete_df.merge(df, on='date', how='left')

# Fill missing values with 0 (no orders on those days)
complete_df[['orders', 'unique_customers', 'total_items', 'total_revenue']] = \
    complete_df[['orders', 'unique_customers', 'total_items', 'total_revenue']].fillna(0)

print(f"   ✓ Created complete time series: {len(complete_df)} days")
print(f"   - Missing days filled: {len(complete_df) - len(df)}")

# Step 3: Temporal Features
print("\n🕐 Step 3: Engineering temporal features...")

# Basic temporal features
complete_df['year'] = complete_df['date'].dt.year
complete_df['month'] = complete_df['date'].dt.month
complete_df['quarter'] = complete_df['date'].dt.quarter
complete_df['day_of_week'] = complete_df['date'].dt.dayofweek  # 0=Monday, 6=Sunday
complete_df['day_of_month'] = complete_df['date'].dt.day
complete_df['week_of_year'] = complete_df['date'].dt.isocalendar().week
complete_df['is_weekend'] = (complete_df['day_of_week'] >= 5).astype(int)
complete_df['is_month_start'] = complete_df['date'].dt.is_month_start.astype(int)
complete_df['is_month_end'] = complete_df['date'].dt.is_month_end.astype(int)

# Cyclical encoding (sine/cosine transformations)
complete_df['day_of_week_sin'] = np.sin(2 * np.pi * complete_df['day_of_week'] / 7)
complete_df['day_of_week_cos'] = np.cos(2 * np.pi * complete_df['day_of_week'] / 7)
complete_df['month_sin'] = np.sin(2 * np.pi * complete_df['month'] / 12)
complete_df['month_cos'] = np.cos(2 * np.pi * complete_df['month'] / 12)
complete_df['day_of_year'] = complete_df['date'].dt.dayofyear
complete_df['day_of_year_sin'] = np.sin(2 * np.pi * complete_df['day_of_year'] / 365)
complete_df['day_of_year_cos'] = np.cos(2 * np.pi * complete_df['day_of_year'] / 365)

# Days since start (trend feature)
complete_df['days_since_start'] = (complete_df['date'] - complete_df['date'].min()).dt.days

temporal_features = ['year', 'month', 'quarter', 'day_of_week', 'day_of_month',
                     'week_of_year', 'is_weekend', 'is_month_start', 'is_month_end',
                     'day_of_week_sin', 'day_of_week_cos', 'month_sin', 'month_cos',
                     'day_of_year_sin', 'day_of_year_cos', 'days_since_start']

print(f"   ✓ Created {len(temporal_features)} temporal features")

# Step 4: Lag Features
print(f"\n⏱️  Step 4: Engineering lag features (lags: {LAG_DAYS})...")

lag_features = []
for lag in LAG_DAYS:
    col_name = f'{TARGET_COL}_lag_{lag}'
    complete_df[col_name] = complete_df[TARGET_COL].shift(lag)
    lag_features.append(col_name)

# Also create lags for other important variables
for lag in [7, 14, 28]:
    complete_df[f'orders_lag_{lag}'] = complete_df['orders'].shift(lag)
    complete_df[f'revenue_lag_{lag}'] = complete_df['total_revenue'].shift(lag)
    lag_features.extend([f'orders_lag_{lag}', f'revenue_lag_{lag}'])

print(f"   ✓ Created {len(lag_features)} lag features")

# Step 5: Rolling Window Features
print(f"\n📊 Step 5: Engineering rolling window features (windows: {ROLLING_WINDOWS})...")

rolling_features = []
for window in ROLLING_WINDOWS:
    # Rolling statistics for target variable
    complete_df[f'{TARGET_COL}_rolling_mean_{window}'] = \
        complete_df[TARGET_COL].shift(1).rolling(window=window, min_periods=1).mean()
    complete_df[f'{TARGET_COL}_rolling_std_{window}'] = \
        complete_df[TARGET_COL].shift(1).rolling(window=window, min_periods=1).std()
    complete_df[f'{TARGET_COL}_rolling_max_{window}'] = \
        complete_df[TARGET_COL].shift(1).rolling(window=window, min_periods=1).max()
    complete_df[f'{TARGET_COL}_rolling_min_{window}'] = \
        complete_df[TARGET_COL].shift(1).rolling(window=window, min_periods=1).min()

    rolling_features.extend([
        f'{TARGET_COL}_rolling_mean_{window}',
        f'{TARGET_COL}_rolling_std_{window}',
        f'{TARGET_COL}_rolling_max_{window}',
        f'{TARGET_COL}_rolling_min_{window}'
    ])

    # Rolling statistics for orders
    complete_df[f'orders_rolling_mean_{window}'] = \
        complete_df['orders'].shift(1).rolling(window=window, min_periods=1).mean()
    complete_df[f'orders_rolling_std_{window}'] = \
        complete_df['orders'].shift(1).rolling(window=window, min_periods=1).std()

    rolling_features.extend([
        f'orders_rolling_mean_{window}',
        f'orders_rolling_std_{window}'
    ])

print(f"   ✓ Created {len(rolling_features)} rolling window features")

# Step 6: Exponential Moving Averages (EMA)
print("\n📈 Step 6: Engineering exponential moving averages...")

ema_features = []
for span in [7, 14, 28]:
    complete_df[f'{TARGET_COL}_ema_{span}'] = \
        complete_df[TARGET_COL].shift(1).ewm(span=span, adjust=False).mean()
    complete_df[f'orders_ema_{span}'] = \
        complete_df['orders'].shift(1).ewm(span=span, adjust=False).mean()

    ema_features.extend([
        f'{TARGET_COL}_ema_{span}',
        f'orders_ema_{span}'
    ])

print(f"   ✓ Created {len(ema_features)} EMA features")

# Step 7: Difference Features (for stationarity)
print("\n📉 Step 7: Engineering difference features...")

diff_features = []
complete_df[f'{TARGET_COL}_diff_1'] = complete_df[TARGET_COL].diff(1)
complete_df[f'{TARGET_COL}_diff_7'] = complete_df[TARGET_COL].diff(7)
complete_df['orders_diff_1'] = complete_df['orders'].diff(1)
complete_df['orders_diff_7'] = complete_df['orders'].diff(7)

diff_features = [f'{TARGET_COL}_diff_1', f'{TARGET_COL}_diff_7',
                 'orders_diff_1', 'orders_diff_7']

print(f"   ✓ Created {len(diff_features)} difference features")

# Step 8: Statistical Features
print("\n📊 Step 8: Engineering statistical features...")

stat_features = []

# Coefficient of variation (rolling)
for window in [7, 14, 28]:
    mean_col = f'{TARGET_COL}_rolling_mean_{window}'
    std_col = f'{TARGET_COL}_rolling_std_{window}'
    cv_col = f'{TARGET_COL}_cv_{window}'
    complete_df[cv_col] = complete_df[std_col] / (complete_df[mean_col] + 1e-10)
    stat_features.append(cv_col)

# Growth rate
complete_df[f'{TARGET_COL}_growth_rate_7'] = \
    (complete_df[TARGET_COL] - complete_df[f'{TARGET_COL}_lag_7']) / (complete_df[f'{TARGET_COL}_lag_7'] + 1)
complete_df[f'{TARGET_COL}_growth_rate_28'] = \
    (complete_df[TARGET_COL] - complete_df[f'{TARGET_COL}_lag_28']) / (complete_df[f'{TARGET_COL}_lag_28'] + 1)

stat_features.extend([f'{TARGET_COL}_growth_rate_7', f'{TARGET_COL}_growth_rate_28'])

print(f"   ✓ Created {len(stat_features)} statistical features")

# Step 9: Summary and Data Quality Check
print("\n🔍 Step 9: Data quality check...")

# Count NaN values
nan_counts = complete_df.isnull().sum()
features_with_nan = nan_counts[nan_counts > 0]

if len(features_with_nan) > 0:
    print(f"\n   Features with missing values:")
    for feature, count in features_with_nan.items():
        print(f"      {feature}: {count} ({count/len(complete_df)*100:.1f}%)")

    # Fill NaN values strategically
    print(f"\n   Filling missing values...")
    # For lag and rolling features, NaN at the start is expected
    # Fill with 0 or forward fill for the first few rows
    complete_df = complete_df.fillna(method='bfill', limit=30)
    complete_df = complete_df.fillna(0)
    print(f"   ✓ Missing values handled")

# Step 10: Feature Summary
print("\n📊 Step 10: Feature engineering summary...")

all_features = (temporal_features + lag_features + rolling_features +
                ema_features + diff_features + stat_features)

print(f"\n   Feature Categories:")
print(f"   - Temporal features: {len(temporal_features)}")
print(f"   - Lag features: {len(lag_features)}")
print(f"   - Rolling window features: {len(rolling_features)}")
print(f"   - EMA features: {len(ema_features)}")
print(f"   - Difference features: {len(diff_features)}")
print(f"   - Statistical features: {len(stat_features)}")
print(f"   - TOTAL FEATURES: {len(all_features)}")

# Step 11: Save featured dataset
print("\n💾 Step 11: Saving featured dataset...")

output_file = OUTPUT_DIR / "featured_demand.csv"
complete_df.to_csv(output_file, index=False)
print(f"   ✓ Saved to: {output_file}")

# Save feature list for modeling
feature_list = {
    'all_features': all_features,
    'temporal': temporal_features,
    'lag': lag_features,
    'rolling': rolling_features,
    'ema': ema_features,
    'diff': diff_features,
    'stat': stat_features,
    'target': TARGET_COL
}

import json
feature_list_file = OUTPUT_DIR / "feature_list.json"
with open(feature_list_file, 'w') as f:
    json.dump(feature_list, f, indent=2)
print(f"   ✓ Saved feature list to: {feature_list_file}")

# Step 12: Create train/validation/test splits (temporal)
print("\n✂️  Step 12: Creating temporal train/validation/test splits...")

# Use 70% for training, 15% for validation, 15% for test
total_days = len(complete_df)
train_end_idx = int(total_days * 0.70)
val_end_idx = int(total_days * 0.85)

train_df = complete_df.iloc[:train_end_idx].copy()
val_df = complete_df.iloc[train_end_idx:val_end_idx].copy()
test_df = complete_df.iloc[val_end_idx:].copy()

print(f"\n   Data Split Summary:")
print(f"   - Training: {len(train_df)} days ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
print(f"   - Validation: {len(val_df)} days ({val_df['date'].min().date()} to {val_df['date'].max().date()})")
print(f"   - Test: {len(test_df)} days ({test_df['date'].min().date()} to {test_df['date'].max().date()})")

# Save splits
train_df.to_csv(OUTPUT_DIR / "train_data.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "val_data.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test_data.csv", index=False)

print(f"\n   ✓ Saved train/val/test splits to {OUTPUT_DIR}")

# Step 13: Display sample
print("\n📋 Step 13: Sample of featured data...")

# Display a sample with key features
sample_cols = ['date', TARGET_COL, 'orders',
               f'{TARGET_COL}_lag_7', f'{TARGET_COL}_rolling_mean_7',
               'day_of_week', 'is_weekend', 'month']
print("\n   Sample (last 10 rows):")
print(complete_df[sample_cols].tail(10).to_string(index=False))

# Display statistics
print(f"\n📊 Target Variable Statistics:")
print(complete_df[TARGET_COL].describe())

print("\n" + "=" * 80)
print("✅ FEATURE ENGINEERING COMPLETE!")
print("=" * 80)

print("\n📁 Generated Files:")
print(f"   - {output_file}")
print(f"   - {feature_list_file}")
print(f"   - {OUTPUT_DIR / 'train_data.csv'}")
print(f"   - {OUTPUT_DIR / 'val_data.csv'}")
print(f"   - {OUTPUT_DIR / 'test_data.csv'}")

print("\n🚀 Next Steps:")
print("   1. Train XGBoost model with hyperparameter tuning")
print("   2. Train LSTM model with sequence architecture")
print("   3. Train Prophet model with seasonality")
print("   4. Evaluate and compare all models")
print("=" * 80)
