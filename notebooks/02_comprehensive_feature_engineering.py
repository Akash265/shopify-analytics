"""
Comprehensive Feature Engineering - Brazilian E-commerce Dataset
Using ALL 9 datasets with rich features: products, payments, reviews, delivery, geography
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
import warnings
warnings.filterwarnings('ignore')

print("=" * 100)
print("🔧 COMPREHENSIVE FEATURE ENGINEERING - Brazilian E-commerce Dataset")
print("=" * 100)

# Paths
DATA_DIR = Path("data/brazilian_analysis")
OUTPUT_DIR = Path("data/brazilian_processed")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Configuration
LAG_DAYS = [1, 7, 14, 21, 28]
ROLLING_WINDOWS = [7, 14, 28]

print(f"\n⚙️  Configuration:")
print(f"   - Lag features: {LAG_DAYS} days")
print(f"   - Rolling windows: {ROLLING_WINDOWS} days")

# STEP 1: Load merged transactional data
print(f"\n{'=' * 100}")
print("📥 STEP 1: Loading comprehensive merged dataset...")
print("=" * 100)

merged = pd.read_csv(DATA_DIR / 'merged_transactions.csv')
print(f"   ✓ Loaded {len(merged):,} transaction records")
print(f"   ✓ Columns: {len(merged.columns)}")

# Parse dates
date_cols = ['order_purchase_timestamp', 'order_approved_at', 'order_delivered_carrier_date',
             'order_delivered_customer_date', 'order_estimated_delivery_date']
for col in date_cols:
    if col in merged.columns:
        merged[col] = pd.to_datetime(merged[col], errors='coerce')

merged['purchase_date'] = merged['order_purchase_timestamp'].dt.date
merged['purchase_date'] = pd.to_datetime(merged['purchase_date'])

# STEP 2: Calculate additional transaction-level features
print(f"\n{'=' * 100}")
print("🔧 STEP 2: Engineering transaction-level features...")
print("=" * 100)

# Product value features
merged['unit_price'] = merged['price']
merged['total_value'] = merged['price'] + merged['freight_value']
merged['freight_ratio'] = merged['freight_value'] / (merged['price'] + 1e-10)

# Product size/weight features
merged['product_volume'] = (merged['product_length_cm'] * merged['product_height_cm'] *
                            merged['product_width_cm'])
merged['weight_per_volume'] = merged['product_weight_g'] / (merged['product_volume'] + 1e-10)

# Payment features
merged['price_per_installment'] = merged['avg_payment'] / (merged['avg_installments'] + 1e-10)
merged['is_high_installment'] = (merged['avg_installments'] > 3).astype(int)

# Review quality
merged['is_positive_review'] = (merged['avg_review_score'] >= 4).astype(int)
merged['is_negative_review'] = (merged['avg_review_score'] <= 2).astype(int)

# Delivery performance
merged['is_delayed'] = (merged['delivery_delay'] > 0).astype(int)
merged['is_fast_delivery'] = (merged['delivery_time'] < 7).astype(int)

# Geographic - same state seller-customer
merged['same_state'] = (merged['customer_state'] == merged['seller_state']).astype(int)

print(f"   ✓ Created transaction-level features")

# STEP 3: Aggregate to daily level with rich features
print(f"\n{'=' * 100}")
print("📊 STEP 3: Aggregating to daily level with comprehensive features...")
print("=" * 100)

# Create comprehensive daily aggregation
daily_agg = merged.groupby('purchase_date').agg({
    # Basic counts
    'order_id': 'nunique',  # unique orders per day
    'customer_id': 'nunique',  # unique customers
    'product_id': 'nunique',  # unique products sold
    'seller_id': 'nunique',  # unique sellers

    # Revenue metrics
    'price': ['sum', 'mean', 'std', 'min', 'max'],  # price statistics
    'freight_value': ['sum', 'mean'],  # freight statistics
    'total_payment': ['sum', 'mean'],  # payment statistics
    'total_value': 'sum',  # total transaction value

    # Product features
    'product_weight_g': 'mean',  # average product weight
    'product_volume': 'mean',  # average product volume
    'product_photos_qty': 'mean',  # average number of photos
    'product_name_lenght': 'mean',  # average name length

    # Payment features
    'avg_installments': 'mean',  # average installments
    'is_high_installment': 'mean',  # % of high installment purchases
    'payment_count': 'mean',  # average payment methods per order

    # Review features
    'avg_review_score': 'mean',  # average review score
    'is_positive_review': 'mean',  # % positive reviews
    'is_negative_review': 'mean',  # % negative reviews

    # Delivery features
    'delivery_time': 'mean',  # average delivery time
    'delivery_delay': 'mean',  # average delay
    'is_delayed': 'mean',  # % delayed orders
    'is_fast_delivery': 'mean',  # % fast deliveries

    # Geographic features
    'same_state': 'mean',  # % same-state transactions
}).reset_index()

# Flatten column names
daily_agg.columns = ['_'.join(col).strip('_') if col[1] else col[0]
                     for col in daily_agg.columns.values]

# Rename for clarity
daily_agg.rename(columns={
    'purchase_date': 'date',
    'order_id_nunique': 'daily_orders',
    'customer_id_nunique': 'daily_customers',
    'product_id_nunique': 'daily_unique_products',
    'seller_id_nunique': 'daily_unique_sellers',
    'price_sum': 'daily_revenue',
    'price_mean': 'avg_item_price',
    'price_std': 'std_item_price',
    'price_min': 'min_item_price',
    'price_max': 'max_item_price',
    'freight_value_sum': 'daily_freight',
    'freight_value_mean': 'avg_freight',
    'total_payment_sum': 'daily_total_payment',
    'total_payment_mean': 'avg_payment_value',
    'total_value_sum': 'daily_total_value',
    'product_weight_g_mean': 'avg_product_weight',
    'product_volume_mean': 'avg_product_volume',
    'product_photos_qty_mean': 'avg_product_photos',
    'product_name_lenght_mean': 'avg_product_name_length',
    'avg_installments_mean': 'avg_installments',
    'is_high_installment_mean': 'pct_high_installment',
    'payment_count_mean': 'avg_payment_methods',
    'avg_review_score_mean': 'avg_review_score',
    'is_positive_review_mean': 'pct_positive_reviews',
    'is_negative_review_mean': 'pct_negative_reviews',
    'delivery_time_mean': 'avg_delivery_time',
    'delivery_delay_mean': 'avg_delivery_delay',
    'is_delayed_mean': 'pct_delayed_orders',
    'is_fast_delivery_mean': 'pct_fast_delivery',
    'same_state_mean': 'pct_same_state'
}, inplace=True)

print(f"   ✓ Created daily aggregation with {len(daily_agg.columns)} features")
print(f"   ✓ Date range: {daily_agg['date'].min()} to {daily_agg['date'].max()}")
print(f"   ✓ Total days: {len(daily_agg)}")

# STEP 4: Fill missing dates
print(f"\n{'=' * 100}")
print("📅 STEP 4: Creating complete time series (filling missing dates)...")
print("=" * 100)

date_range = pd.date_range(start=daily_agg['date'].min(), end=daily_agg['date'].max(), freq='D')
complete_df = pd.DataFrame({'date': date_range})
complete_df = complete_df.merge(daily_agg, on='date', how='left')

# Fill missing values with 0 for counts and NaN for averages
count_cols = ['daily_orders', 'daily_customers', 'daily_unique_products', 'daily_unique_sellers',
              'daily_revenue', 'daily_freight', 'daily_total_payment', 'daily_total_value']
complete_df[count_cols] = complete_df[count_cols].fillna(0)

print(f"   ✓ Complete time series: {len(complete_df)} days")
print(f"   ✓ Missing days filled: {len(complete_df) - len(daily_agg)}")

# STEP 5: Temporal Features
print(f"\n{'=' * 100}")
print("🕐 STEP 5: Engineering temporal features...")
print("=" * 100)

complete_df['year'] = complete_df['date'].dt.year
complete_df['month'] = complete_df['date'].dt.month
complete_df['quarter'] = complete_df['date'].dt.quarter
complete_df['day_of_week'] = complete_df['date'].dt.dayofweek
complete_df['day_of_month'] = complete_df['date'].dt.day
complete_df['week_of_year'] = complete_df['date'].dt.isocalendar().week
complete_df['is_weekend'] = (complete_df['day_of_week'] >= 5).astype(int)
complete_df['is_month_start'] = complete_df['date'].dt.is_month_start.astype(int)
complete_df['is_month_end'] = complete_df['date'].dt.is_month_end.astype(int)
complete_df['days_since_start'] = (complete_df['date'] - complete_df['date'].min()).dt.days

# Cyclical encoding
complete_df['day_of_week_sin'] = np.sin(2 * np.pi * complete_df['day_of_week'] / 7)
complete_df['day_of_week_cos'] = np.cos(2 * np.pi * complete_df['day_of_week'] / 7)
complete_df['month_sin'] = np.sin(2 * np.pi * complete_df['month'] / 12)
complete_df['month_cos'] = np.cos(2 * np.pi * complete_df['month'] / 12)
complete_df['day_of_year'] = complete_df['date'].dt.dayofyear
complete_df['day_of_year_sin'] = np.sin(2 * np.pi * complete_df['day_of_year'] / 365)
complete_df['day_of_year_cos'] = np.cos(2 * np.pi * complete_df['day_of_year'] / 365)

temporal_features = ['year', 'month', 'quarter', 'day_of_week', 'day_of_month',
                     'week_of_year', 'is_weekend', 'is_month_start', 'is_month_end',
                     'days_since_start', 'day_of_week_sin', 'day_of_week_cos',
                     'month_sin', 'month_cos', 'day_of_year_sin', 'day_of_year_cos']

print(f"   ✓ Created {len(temporal_features)} temporal features")

# STEP 6: Lag Features (for multiple target variables)
print(f"\n{'=' * 100}")
print(f"⏱️  STEP 6: Engineering lag features...")
print("=" * 100)

target_vars = ['daily_revenue', 'daily_orders', 'daily_customers',
               'daily_total_payment', 'avg_review_score']

lag_features = []
for target in target_vars:
    if target in complete_df.columns:
        for lag in LAG_DAYS:
            col_name = f'{target}_lag_{lag}'
            complete_df[col_name] = complete_df[target].shift(lag)
            lag_features.append(col_name)

print(f"   ✓ Created {len(lag_features)} lag features for {len(target_vars)} target variables")

# STEP 7: Rolling Window Features
print(f"\n{'=' * 100}")
print(f"📊 STEP 7: Engineering rolling window features...")
print("=" * 100)

rolling_targets = ['daily_revenue', 'daily_orders', 'daily_customers',
                   'avg_item_price', 'avg_review_score', 'avg_delivery_time']

rolling_features = []
for target in rolling_targets:
    if target in complete_df.columns:
        for window in ROLLING_WINDOWS:
            # Mean
            col_name = f'{target}_rolling_mean_{window}'
            complete_df[col_name] = complete_df[target].shift(1).rolling(window=window, min_periods=1).mean()
            rolling_features.append(col_name)

            # Std
            col_name = f'{target}_rolling_std_{window}'
            complete_df[col_name] = complete_df[target].shift(1).rolling(window=window, min_periods=1).std()
            rolling_features.append(col_name)

            # Max
            col_name = f'{target}_rolling_max_{window}'
            complete_df[col_name] = complete_df[target].shift(1).rolling(window=window, min_periods=1).max()
            rolling_features.append(col_name)

            # Min
            col_name = f'{target}_rolling_min_{window}'
            complete_df[col_name] = complete_df[target].shift(1).rolling(window=window, min_periods=1).min()
            rolling_features.append(col_name)

print(f"   ✓ Created {len(rolling_features)} rolling window features")

# STEP 8: Exponential Moving Averages
print(f"\n{'=' * 100}")
print("📈 STEP 8: Engineering exponential moving averages...")
print("=" * 100)

ema_targets = ['daily_revenue', 'daily_orders', 'avg_item_price', 'avg_review_score']
ema_features = []

for target in ema_targets:
    if target in complete_df.columns:
        for span in [7, 14, 28]:
            col_name = f'{target}_ema_{span}'
            complete_df[col_name] = complete_df[target].shift(1).ewm(span=span, adjust=False).mean()
            ema_features.append(col_name)

print(f"   ✓ Created {len(ema_features)} EMA features")

# STEP 9: Difference Features (for stationarity)
print(f"\n{'=' * 100}")
print("📉 STEP 9: Engineering difference features...")
print("=" * 100)

diff_targets = ['daily_revenue', 'daily_orders', 'avg_item_price']
diff_features = []

for target in diff_targets:
    if target in complete_df.columns:
        complete_df[f'{target}_diff_1'] = complete_df[target].diff(1)
        complete_df[f'{target}_diff_7'] = complete_df[target].diff(7)
        diff_features.extend([f'{target}_diff_1', f'{target}_diff_7'])

print(f"   ✓ Created {len(diff_features)} difference features")

# STEP 10: Statistical Features
print(f"\n{'=' * 100}")
print("📊 STEP 10: Engineering statistical features...")
print("=" * 100)

stat_features = []

# Coefficient of variation (CV)
for window in [7, 14, 28]:
    mean_col = f'daily_revenue_rolling_mean_{window}'
    std_col = f'daily_revenue_rolling_std_{window}'
    if mean_col in complete_df.columns and std_col in complete_df.columns:
        cv_col = f'daily_revenue_cv_{window}'
        complete_df[cv_col] = complete_df[std_col] / (complete_df[mean_col] + 1e-10)
        stat_features.append(cv_col)

# Growth rates
for target in ['daily_revenue', 'daily_orders']:
    if target in complete_df.columns:
        complete_df[f'{target}_growth_rate_7'] = \
            (complete_df[target] - complete_df[f'{target}_lag_7']) / (complete_df[f'{target}_lag_7'] + 1)
        complete_df[f'{target}_growth_rate_28'] = \
            (complete_df[target] - complete_df[f'{target}_lag_28']) / (complete_df[f'{target}_lag_28'] + 1)
        stat_features.extend([f'{target}_growth_rate_7', f'{target}_growth_rate_28'])

# Average basket size
complete_df['avg_basket_size'] = complete_df['daily_revenue'] / (complete_df['daily_orders'] + 1)

# Customer frequency
complete_df['customer_order_ratio'] = complete_df['daily_orders'] / (complete_df['daily_customers'] + 1)

stat_features.extend(['avg_basket_size', 'customer_order_ratio'])

print(f"   ✓ Created {len(stat_features)} statistical features")

# STEP 11: Handle missing values
print(f"\n{'=' * 100}")
print("🔍 STEP 11: Handling missing values...")
print("=" * 100)

# Fill NaN values
missing_before = complete_df.isnull().sum().sum()
complete_df = complete_df.fillna(method='bfill', limit=30)
complete_df = complete_df.fillna(0)
missing_after = complete_df.isnull().sum().sum()

print(f"   ✓ Missing values before: {missing_before:,}")
print(f"   ✓ Missing values after: {missing_after:,}")

# STEP 12: Feature Summary
print(f"\n{'=' * 100}")
print("📊 STEP 12: Feature engineering summary...")
print("=" * 100)

all_features = temporal_features + lag_features + rolling_features + ema_features + diff_features + stat_features

print(f"\n   Feature Categories:")
print(f"   - Temporal features: {len(temporal_features)}")
print(f"   - Lag features: {len(lag_features)}")
print(f"   - Rolling window features: {len(rolling_features)}")
print(f"   - EMA features: {len(ema_features)}")
print(f"   - Difference features: {len(diff_features)}")
print(f"   - Statistical features: {len(stat_features)}")
print(f"   - TOTAL ENGINEERED FEATURES: {len(all_features)}")

# Original aggregated features
original_features = [col for col in complete_df.columns if col not in all_features + ['date']]
print(f"   - Original aggregated features: {len(original_features)}")
print(f"   - GRAND TOTAL FEATURES: {len(all_features) + len(original_features)}")

# STEP 13: Save featured dataset
print(f"\n{'=' * 100}")
print("💾 STEP 13: Saving comprehensive featured dataset...")
print("=" * 100)

output_file = OUTPUT_DIR / "comprehensive_featured_demand.csv"
complete_df.to_csv(output_file, index=False)
print(f"   ✓ Saved to: {output_file}")
print(f"   ✓ Shape: {complete_df.shape}")

# Save feature metadata
feature_metadata = {
    'temporal_features': temporal_features,
    'lag_features': lag_features,
    'rolling_features': rolling_features,
    'ema_features': ema_features,
    'diff_features': diff_features,
    'stat_features': stat_features,
    'original_features': original_features,
    'all_engineered_features': all_features,
    'target_variables': {
        'primary': 'daily_revenue',
        'secondary': ['daily_orders', 'daily_customers', 'daily_total_payment']
    },
    'total_features': len(all_features) + len(original_features),
    'total_days': len(complete_df)
}

with open(OUTPUT_DIR / 'comprehensive_feature_metadata.json', 'w') as f:
    json.dump(feature_metadata, f, indent=2)
print(f"   ✓ Saved feature metadata")

# STEP 14: Train/Validation/Test Split
print(f"\n{'=' * 100}")
print("✂️  STEP 14: Creating temporal train/validation/test splits...")
print("=" * 100)

# 70% train, 15% validation, 15% test
total_days = len(complete_df)
train_end_idx = int(total_days * 0.70)
val_end_idx = int(total_days * 0.85)

train_df = complete_df.iloc[:train_end_idx].copy()
val_df = complete_df.iloc[train_end_idx:val_end_idx].copy()
test_df = complete_df.iloc[val_end_idx:].copy()

print(f"\n   Split Summary:")
print(f"   - Training:   {len(train_df):>3} days ({train_df['date'].min().date()} to {train_df['date'].max().date()})")
print(f"   - Validation: {len(val_df):>3} days ({val_df['date'].min().date()} to {val_df['date'].max().date()})")
print(f"   - Test:       {len(test_df):>3} days ({test_df['date'].min().date()} to {test_df['date'].max().date()})")

# Save splits
train_df.to_csv(OUTPUT_DIR / "train_data.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "val_data.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test_data.csv", index=False)
print(f"\n   ✓ Saved train/val/test splits")

# STEP 15: Display sample
print(f"\n{'=' * 100}")
print("📋 STEP 15: Sample of featured data...")
print("=" * 100)

sample_cols = ['date', 'daily_revenue', 'daily_orders', 'avg_review_score',
               'daily_revenue_lag_7', 'daily_revenue_rolling_mean_7',
               'avg_basket_size', 'is_weekend']
print("\n   Sample (last 10 rows):")
print(complete_df[sample_cols].tail(10).to_string(index=False))

print(f"\n📊 Target Variable Statistics (daily_revenue):")
print(complete_df['daily_revenue'].describe())

print("\n" + "=" * 100)
print("✅ COMPREHENSIVE FEATURE ENGINEERING COMPLETE!")
print("=" * 100)

print(f"\n📊 Final Dataset Summary:")
print(f"   - Total days: {len(complete_df)}")
print(f"   - Total features: {len(complete_df.columns) - 1}")  # -1 for date column
print(f"   - Engineered features: {len(all_features)}")
print(f"   - Original aggregated features: {len(original_features)}")

print(f"\n📁 Generated Files:")
print(f"   - {output_file}")
print(f"   - {OUTPUT_DIR / 'comprehensive_feature_metadata.json'}")
print(f"   - {OUTPUT_DIR / 'train_data.csv'}")
print(f"   - {OUTPUT_DIR / 'val_data.csv'}")
print(f"   - {OUTPUT_DIR / 'test_data.csv'}")

print(f"\n🚀 Next Steps:")
print(f"   1. Train XGBoost model with hyperparameter tuning")
print(f"   2. Train LSTM model with sequence architecture")
print(f"   3. Train Prophet model with seasonality")
print(f"   4. Evaluate all models with MAE, RMSE, MAPE, WMAPE")
print(f"   5. Create interactive dashboard")
print("=" * 100)
